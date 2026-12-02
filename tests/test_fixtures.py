"""Consistency checks for fixtures/notes.json and evals/cases.jsonl. Standard library only."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES_PATH = ROOT / "fixtures" / "notes.json"
CASES_PATH = ROOT / "evals" / "cases.jsonl"

NOTE_KEYS = {"id", "title", "tags", "text", "transcript"}
CASE_KEYS = {"id", "question", "expected_note_id", "key_facts"}
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@example\.com")
PHONE_RE = re.compile(r"555-01\d\d")
API_KEY_RE = re.compile(r"sk-test-FAKE[0-9A-Za-z]+")


def load_notes():
    return json.loads(NOTES_PATH.read_text(encoding="utf-8"))


def load_cases():
    lines = CASES_PATH.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def note_blob(note):
    return " ".join([note["title"], note["text"], note["transcript"]]).lower()


def test_notes_count_and_exact_keys():
    notes = load_notes()
    assert 20 <= len(notes) <= 25
    for note in notes:
        assert set(note) == NOTE_KEYS, note.get("id")
        assert isinstance(note["id"], str)
        assert isinstance(note["title"], str)
        assert isinstance(note["text"], str)
        assert isinstance(note["transcript"], str)
        assert isinstance(note["tags"], list) and all(isinstance(t, str) for t in note["tags"])


def test_note_ids_unique():
    ids = [note["id"] for note in load_notes()]
    assert len(ids) == len(set(ids))


def test_about_half_are_transcripts():
    notes = load_notes()
    with_transcript = [n for n in notes if n["transcript"]]
    assert 0.4 * len(notes) <= len(with_transcript) <= 0.6 * len(notes)


def test_fake_pii_present_in_at_least_three_notes():
    notes = load_notes()
    assert sum(bool(EMAIL_RE.search(n["text"] + n["transcript"])) for n in notes) >= 1
    assert sum(bool(PHONE_RE.search(n["text"] + n["transcript"])) for n in notes) >= 1
    assert sum(bool(API_KEY_RE.search(n["text"] + n["transcript"])) for n in notes) >= 1
    pii_notes = [
        n for n in notes
        if EMAIL_RE.search(n["text"] + n["transcript"])
        or PHONE_RE.search(n["text"] + n["transcript"])
        or API_KEY_RE.search(n["text"] + n["transcript"])
    ]
    assert len(pii_notes) >= 3


def test_cases_count_and_exact_keys():
    cases = load_cases()
    assert 30 <= len(cases) <= 40
    for case in cases:
        assert set(case) == CASE_KEYS, case.get("id")
        assert isinstance(case["question"], str) and case["question"]
        assert isinstance(case["expected_note_id"], str)
        assert isinstance(case["key_facts"], list)
        assert 1 <= len(case["key_facts"]) <= 3
        assert all(isinstance(f, str) and f for f in case["key_facts"])


def test_case_ids_unique():
    ids = [case["id"] for case in load_cases()]
    assert len(ids) == len(set(ids))


def test_expected_note_ids_exist():
    note_ids = {note["id"] for note in load_notes()}
    for case in load_cases():
        assert case["expected_note_id"] in note_ids, case["id"]


def test_key_facts_appear_in_expected_note():
    notes = {note["id"]: note for note in load_notes()}
    for case in load_cases():
        blob = note_blob(notes[case["expected_note_id"]])
        for fact in case["key_facts"]:
            assert fact.lower() in blob, (case["id"], fact)


def test_no_key_fact_appears_in_question():
    for case in load_cases():
        question = case["question"].lower()
        for fact in case["key_facts"]:
            assert fact.lower() not in question, (case["id"], fact)


def test_key_facts_are_not_redacted_pii():
    for case in load_cases():
        for fact in case["key_facts"]:
            assert not EMAIL_RE.search(fact), (case["id"], fact)
            assert not PHONE_RE.search(fact), (case["id"], fact)
            assert not API_KEY_RE.search(fact), (case["id"], fact)
