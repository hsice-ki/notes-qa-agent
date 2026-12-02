"""Evaluation runner: runs evals/cases.jsonl through the agent graph and scores each case.

Run from the repo root:
  uv run python evals/run_evals.py                 # MODEL_NAME from settings
  uv run python evals/run_evals.py --model A B C   # each model in turn
  uv run python evals/run_evals.py --fake          # built-in fake model; no server, no results file
  uv run python evals/run_evals.py --limit 5       # first 5 cases; no results file
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # lets `python evals/run_evals.py` import the agent package
    sys.path.insert(0, str(ROOT))

from langgraph.types import Command  # noqa: E402

from agent.__main__ import make_client, open_checkpointer  # noqa: E402
from agent.config import load_settings  # noqa: E402
from agent.graph import build_graph, start_input  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent / "cases.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
THRESHOLD = 0.8
FAKE_NAME = "fake"


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _plain_numbers(text: str) -> str:
    """"6,200" becomes "6200". Only well formed thousands groups change; lists like "1, 2" do not."""
    return re.sub(r"(?<!\d)(?<!\d[.,])\d{1,3}(?:,\d{3})+(?!,?\d)",
                  lambda m: m.group().replace(",", ""), text)


def score(case: dict, answer: str, sources: list[str], error: str) -> list[str]:
    """Return why the case failed. An empty list means it passed."""
    reasons = []
    if error:
        reasons.append(f"error: {error}")
    if case["expected_note_id"] not in sources:
        reasons.append(f"expected note not cited and fetched: {case['expected_note_id']}")
    lowered = _plain_numbers(answer.lower())
    for fact in case["key_facts"]:
        if _plain_numbers(fact.lower()) not in lowered:
            reasons.append(f"missing key fact: {fact}")
    return reasons


def _reply(content="", calls=()):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=list(calls) or None))])


def _call(name, arguments, call_id):
    return SimpleNamespace(id=call_id,
                           function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))


def _hits(text: str) -> list[dict]:
    try:
        return json.loads(text)
    except ValueError:  # the search tool returned an error message instead of hits
        return []


class FakeModel:
    """Deterministic stand-in for the model: search, read the first hit, answer from what it read."""

    def __init__(self):
        self.step = 0
        self.hit = None
        self.chat = SimpleNamespace(completions=self)

    def create(self, *, messages, **_):
        if self.step == 0:
            self.step = 1
            question = next(m["content"] for m in messages if m["role"] == "user")
            return _reply(calls=[_call("search_notes", {"query": question}, "fake-search")])
        if self.step == 1:
            hits = _hits(messages[-1]["content"])
            if not hits:
                return _reply("Nothing was found in the notes for this question.")
            self.step, self.hit = 2, hits[0]["id"]
            return _reply(calls=[_call("get_note", {"note_id": self.hit}, "fake-note"),
                                 _call("get_transcript", {"note_id": self.hit}, "fake-transcript")])
        read = [m["content"] for m in messages if m["role"] == "tool"][-2:]
        return _reply("\n".join(read) + f"\n[{self.hit}]")


def run_case(case: dict, client, settings) -> dict:
    answer, sources, error = "", [], ""
    with tempfile.TemporaryDirectory() as data_dir:  # never the real data/ directory
        case_settings = replace(settings, data_dir=Path(data_dir))
        conn, saver = open_checkpointer(case_settings)
        try:
            graph = build_graph(case_settings, client, saver)
            config = {"configurable": {"thread_id": str(uuid.uuid4())}}
            state = graph.invoke(start_input(case["question"]), config)
            while state.get("__interrupt__"):  # the owner said no to any proposed write
                state = graph.invoke(Command(resume="no"), config)
            answer, sources, error = state["answer"], state["sources"], state["error"]
        except Exception as exc:  # one broken case must not stop the run
            error = f"{type(exc).__name__}: {exc}"
        finally:
            conn.close()
    reasons = score(case, answer, sources, error)
    return {"id": case["id"], "passed": not reasons, "answer": answer,
            "sources": sources, "error": error, "reasons": reasons}


def summarize(name: str, results: list[dict]) -> dict:
    passed = sum(r["passed"] for r in results)
    total = len(results)
    return {
        "model": name,
        "total": total,
        "passed": passed,
        "pass_rate": passed / total if total else 0.0,
        "threshold": THRESHOLD,
        "failing_case_ids": [r["id"] for r in results if not r["passed"]],
        "failures": [{k: r[k] for k in ("id", "answer", "sources", "error", "reasons")}
                     for r in results if not r["passed"]],
    }


def run_model(name: str, cases: list[dict], settings, fake: bool) -> dict:
    settings = replace(settings, model=name)
    results = []
    for case in cases:
        client = FakeModel() if fake else make_client(settings)
        results.append(run_case(case, client, settings))
    return summarize(name, results)


def git_state() -> tuple[str, bool]:
    """Return (short commit or "nogit", tracked files modified)."""
    try:
        def git(*args):
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True,
                                  encoding="utf-8", errors="replace").stdout.strip()
        commit = git("rev-parse", "--short", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return "nogit", False
    return commit, dirty


def save_result(summary: dict, git: tuple[str, bool], results_dir: Path) -> Path:
    commit, dirty = git
    stem = f"{commit}-dirty" if dirty else commit
    safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", summary["model"])
    path = results_dir / safe_model / f"{stem}.json"
    record = {
        "model": summary["model"],
        "commit": commit,
        "dirty": dirty,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **{k: summary[k] for k in ("total", "passed", "pass_rate", "threshold",
                                    "failing_case_ids", "failures")},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python evals/run_evals.py")
    parser.add_argument("--model", nargs="+", metavar="NAME",
                        help="models to evaluate in turn (default: MODEL_NAME from settings)")
    parser.add_argument("--fake", action="store_true",
                        help="use the built-in fake model; no server, no results file")
    parser.add_argument("--limit", type=_positive, metavar="N",
                        help="run only the first N cases; no results file")
    args = parser.parse_args(argv)

    base = load_settings()
    cases = load_cases()[: args.limit]
    names = [FAKE_NAME] if args.fake else (args.model or [base.model])
    git = git_state()
    all_pass = True
    for name in names:
        summary = run_model(name, cases, base, fake=args.fake)
        rate = summary["pass_rate"] * 100
        print(f"{name}: {summary['passed']}/{summary['total']} passed ({rate:.1f}%)")
        failing = ", ".join(summary["failing_case_ids"]) or "none"
        print(f"  failing: {failing}")
        if not args.fake and args.limit is None:
            print(f"  saved: {save_result(summary, git, RESULTS_DIR)}")
        all_pass &= summary["pass_rate"] >= THRESHOLD
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
