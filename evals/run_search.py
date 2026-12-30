"""Search check: does the right note come back in the top 3 for reworded questions?

Compares keyword search with the search the agent uses. Needs EMBEDDING_MODEL in LM Studio.

Run from the repo root:
  uv run python evals/run_search.py
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # lets `python evals/run_search.py` import the agent package
    sys.path.insert(0, str(ROOT))

from agent.__main__ import make_client  # noqa: E402
from agent.config import load_settings  # noqa: E402
from agent.retrieval import find_notes  # noqa: E402
from agent.tools import search_notes  # noqa: E402
from evals.run_evals import load_cases  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent / "search_cases.jsonl"
NOTES_PATH = ROOT / "fixtures" / "notes.json"
TOP = 3
GOAL = 9


def rank(note_ids: list[str], expected: str) -> int | None:
    return note_ids.index(expected) + 1 if expected in note_ids else None


def report(name: str, search) -> int:
    cases = load_cases(CASES_PATH)
    ranks = [rank([hit["id"] for hit in search(c["query"])], c["expected_note_id"]) for c in cases]
    found = sum(r is not None and r <= TOP for r in ranks)
    print(f"{name}: right note in the top {TOP} for {found}/{len(cases)}")
    for case, r in zip(cases, ranks):
        print(f"  {r or '-':>2}  {case['query']}")
    return found


def main() -> int:
    settings = load_settings()
    client = make_client(settings)

    def stop(event, message):  # a silent fallback to keywords would make this check meaningless
        raise SystemExit(message)

    report("keywords", lambda query: search_notes(NOTES_PATH, query))
    with tempfile.TemporaryDirectory() as folder:
        found = report("keywords and meaning", lambda query: find_notes(
            NOTES_PATH, query, vectors_path=Path(folder) / "vectors.json",
            client=client, model=settings.embedding_model, log=stop))
    return 0 if found >= GOAL else 1


if __name__ == "__main__":
    raise SystemExit(main())
