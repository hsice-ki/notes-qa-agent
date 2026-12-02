import json
from datetime import datetime, timedelta
from pathlib import Path

from agent.audit import log


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_appends_one_line_per_call(tmp_path):
    path = tmp_path / "audit.jsonl"
    log(path, "request", question="what is in note-001?")
    log(path, "tool_result", note_id="note-001")

    records = read_lines(path)
    assert [r["event"] for r in records] == ["request", "tool_result"]
    assert records[1]["note_id"] == "note-001"


def test_timestamp_is_utc_iso(tmp_path):
    path = tmp_path / "audit.jsonl"
    log(path, "request")

    ts = datetime.fromisoformat(read_lines(path)[0]["ts"])
    assert ts.utcoffset() == timedelta(0)


def test_nested_secret_is_redacted(tmp_path):
    path = tmp_path / "audit.jsonl"
    log(
        path,
        "tool_call",
        args={"contacts": ["jane.doe@example.com", {"phone": "(415) 555-0132"}]},
        note="key sk-FAKEtestKEY0123456789abcdefGH",
    )

    raw = path.read_text(encoding="utf-8")
    assert "jane.doe@example.com" not in raw
    assert "555-0132" not in raw
    assert "sk-FAKE" not in raw
    record = read_lines(path)[0]
    assert record["args"]["contacts"] == ["[EMAIL]", {"phone": "[PHONE]"}]
    assert record["note"] == "key [API_KEY]"


def test_non_serializable_value_is_stringified(tmp_path):
    path = tmp_path / "audit.jsonl"
    log(path, "tool_call", file=Path("notes/fake.json"), count=3)

    record = read_lines(path)[0]
    assert record["file"] == str(Path("notes/fake.json"))
    assert record["count"] == 3


def test_creates_parent_directories(tmp_path):
    path = tmp_path / "data" / "nested" / "audit.jsonl"
    log(path, "request")

    assert path.exists()
