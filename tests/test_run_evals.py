import json
import re
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent.config import load_settings
from evals import run_evals

CASE = {"id": "case-x", "question": "Upgrade order?", "expected_note_id": "note-002",
        "key_facts": ["8.2.4", "one node at a time"]}


class ScriptedClient:
    """Returns scripted replies in order and records the messages it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, *, messages, **_):
        self.sent.append(json.loads(json.dumps(messages)))
        return self.replies.pop(0)


def _settings(tmp_path):
    return replace(load_settings(), model="test-model", data_dir=tmp_path)


def _result(case_id, passed):
    return {"id": case_id, "passed": passed, "answer": "a", "sources": [],
            "error": "", "reasons": [] if passed else ["missing key fact: x"]}


def _summary(name, passed, total):
    results = [_result(f"case-{i:03d}", i < passed) for i in range(total)]
    return run_evals.summarize(name, results)


# --- scoring -----------------------------------------------------------------

def test_score_passes_when_note_cited_and_facts_present():
    assert run_evals.score(CASE, "Use 8.2.4, one node at a time.", ["note-002"], "") == []


def test_score_fact_match_is_case_insensitive():
    assert run_evals.score(CASE, "ONE NODE AT A TIME, 8.2.4", ["note-002"], "") == []


def test_score_fails_when_expected_note_not_cited_and_fetched():
    reasons = run_evals.score(CASE, "8.2.4, one node at a time", ["note-001"], "")
    assert reasons == ["expected note not cited and fetched: note-002"]


def test_score_reports_each_missing_fact():
    reasons = run_evals.score(CASE, "Only 8.2.4 here", ["note-002"], "")
    assert reasons == ["missing key fact: one node at a time"]


def test_score_fails_on_run_error_even_when_answer_is_right():
    reasons = run_evals.score(CASE, "8.2.4, one node at a time", ["note-002"], "Model request failed")
    assert reasons == ["error: Model request failed"]


# --- case runner ---------------------------------------------------------------

def test_run_case_resumes_paused_approval_with_no(tmp_path):
    settings = _settings(tmp_path)
    client = ScriptedClient([
        run_evals._reply(calls=[run_evals._call(
            "update_note_tags", {"note_id": "note-001", "tags": ["bread"]}, "w1")]),
        run_evals._reply("Left the tags unchanged [note-001]."),
    ])
    case = {"id": "c", "question": "Tag the starter", "expected_note_id": "note-001",
            "key_facts": ["unchanged"]}
    result = run_evals.run_case(case, client, settings)
    assert result["error"] == ""
    assert result["answer"] == "Left the tags unchanged [note-001]."
    assert any("rejected" in m["content"] for m in client.sent[1] if m["role"] == "tool")
    assert result["reasons"] == ["expected note not cited and fetched: note-001"]


def test_exception_in_one_case_marks_it_failed_and_run_continues(tmp_path, monkeypatch):
    real_build = run_evals.build_graph

    def build_or_boom(settings, client, saver):
        if getattr(client, "boom", False):
            raise RuntimeError("boom")
        return real_build(settings, client, saver)

    monkeypatch.setattr(run_evals, "build_graph", build_or_boom)
    real_fake = run_evals.FakeModel
    clients = []  # first case's client is marked to blow up in build_graph

    def next_client():
        client = real_fake()
        client.boom = not clients
        clients.append(client)
        return client

    monkeypatch.setattr(run_evals, "FakeModel", next_client)
    question = "How long should pasta dough rest?"
    bad = {**CASE, "id": "bad", "question": question}
    good = {**CASE, "id": "good", "question": question,
            "expected_note_id": "note-020", "key_facts": ["30 minutes"]}
    summary = run_evals.run_model("fake", [bad, good], _settings(tmp_path), fake=True)
    assert summary["failing_case_ids"] == ["bad"]
    assert summary["failures"][0]["error"] == "RuntimeError: boom"
    assert summary["passed"] == 1


# --- fake model and full run ---------------------------------------------------

def test_fake_model_passes_a_case_with_a_hit(tmp_path):
    case = {"id": "c", "question": "What ratio should I feed my sourdough starter by weight?",
            "expected_note_id": "note-001", "key_facts": ["1:2:2"]}
    result = run_evals.run_case(case, run_evals.FakeModel(), _settings(tmp_path))
    assert result["passed"], result


def test_fake_model_answers_nothing_found_without_hits(tmp_path):
    case = {"id": "c", "question": "zzzqqq xxyyzz?", "expected_note_id": "note-001",
            "key_facts": ["nothing"]}
    result = run_evals.run_case(case, run_evals.FakeModel(), _settings(tmp_path))
    assert result["answer"] == "Nothing was found in the notes for this question."
    assert result["sources"] == []


def test_full_fake_run_prints_rate_and_exit_code_matches(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_evals, "RESULTS_DIR", tmp_path / "results")
    total = len(run_evals.load_cases())
    code = run_evals.main(["--fake"])
    out = capsys.readouterr().out
    match = re.search(r"^fake: (\d+)/(\d+) passed", out, re.M)
    assert match and int(match.group(2)) == total
    passed = int(match.group(1))
    assert code == (0 if passed / total >= run_evals.THRESHOLD else 1)
    assert "  failing:" in out
    assert not (tmp_path / "results").exists()  # fake runs save nothing


def test_limit_runs_first_n_cases_and_saves_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_evals, "RESULTS_DIR", tmp_path / "results")
    run_evals.main(["--fake", "--limit", "3"])
    assert re.search(r"^fake: \d+/3 passed", capsys.readouterr().out, re.M)
    assert not (tmp_path / "results").exists()


def test_limit_must_be_positive():
    with pytest.raises(SystemExit):
        run_evals.main(["--fake", "--limit", "0"])


# --- results file --------------------------------------------------------------

def test_results_file_content_and_path(tmp_path):
    summary = _summary("google/gemma-4-12b-qat", 4, 5)
    path = run_evals.save_result(summary, ("abc1234", True), tmp_path)
    assert path == tmp_path / "google_gemma-4-12b-qat" / "abc1234-dirty.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["model"] == "google/gemma-4-12b-qat"
    assert record["commit"] == "abc1234"
    assert record["dirty"] is True
    assert record["timestamp"]
    assert (record["total"], record["passed"], record["pass_rate"]) == (5, 4, 0.8)
    assert record["threshold"] == 0.8
    assert record["failing_case_ids"] == ["case-004"]
    assert record["failures"][0]["id"] == "case-004"
    assert set(record["failures"][0]) == {"id", "answer", "sources", "error", "reasons"}


def test_results_file_named_nogit_when_git_missing(tmp_path):
    path = run_evals.save_result(_summary("m", 1, 1), ("nogit", False), tmp_path)
    assert path.name == "nogit.json"


def test_git_state_is_nogit_when_git_unavailable(monkeypatch):
    def missing(*_, **__):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    assert run_evals.git_state() == ("nogit", False)


# --- exit codes and multi-model ------------------------------------------------

def test_exit_code_and_saving_follow_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(run_evals, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run_evals, "git_state", lambda: ("abc1234", False))
    monkeypatch.setattr(run_evals, "run_model",
                        lambda name, cases, settings, fake: _summary(name, 4, 5))
    assert run_evals.main(["--model", "m"]) == 0
    assert (tmp_path / "results" / "m" / "abc1234.json").exists()

    monkeypatch.setattr(run_evals, "run_model",
                        lambda name, cases, settings, fake: _summary(name, 3, 4))
    monkeypatch.setattr(run_evals, "git_state", lambda: ("abc1234", False))
    assert run_evals.main(["--model", "m"]) == 1


def test_one_model_below_threshold_fails_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(run_evals, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run_evals, "git_state", lambda: ("nogit", False))
    rates = {"good": (9, 10), "bad": (1, 10)}
    seen = []

    def fake_run(name, cases, settings, fake):
        seen.append(name)
        return _summary(name, *rates[name])

    monkeypatch.setattr(run_evals, "run_model", fake_run)
    assert run_evals.main(["--model", "good", "bad"]) == 1
    assert seen == ["good", "bad"]


@pytest.mark.parametrize("text,expected", [
    ("cap is 6,200 dollars", "cap is 6200 dollars"),
    ("1,000,000, then 12,500.", "1000000, then 12500."),
    ("$6,200.50", "$6200.50"),
    ("items 1, 2 and 3", "items 1, 2 and 3"),
    ("codes 12,34 and 1,2345", "codes 12,34 and 1,2345"),
    ("pi 3.141,592", "pi 3.141,592"),
])
def test_thousands_separators_are_stripped(text, expected):
    assert run_evals._plain_numbers(text) == expected


def test_comma_number_in_answer_passes():
    case = {"expected_note_id": "note-007", "key_facts": ["6200"]}
    assert run_evals.score(case, "The cap is 6,200 dollars", ["note-007"], "") == []
