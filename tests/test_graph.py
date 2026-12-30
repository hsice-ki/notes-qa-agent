import json
import sqlite3
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agent.config import Settings
from agent.graph import build_graph, start_input
from agent.nodes import SEARCH_HINT, UNREAD_HINT

NOTES = [
    {"id": "note-001", "title": "Sourdough starter", "tags": ["cooking"],
     "text": "Feed the starter twice a day.", "transcript": ""},
    {"id": "note-002", "title": "Proxmox cluster upgrade", "tags": ["homelab"],
     "text": "Upgrade one node at a time. Questions to someone@example.com.",
     "transcript": "Quorum needs two of three nodes online during the upgrade."},
]


class FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []  # deep-enough copies of each messages list sent to the model

    def create(self, **kwargs):
        self.sent.append(json.loads(json.dumps(kwargs["messages"])))
        if not self.replies:
            raise AssertionError("model called more times than scripted")
        return self.replies.pop(0)


class FakeClient:
    def __init__(self, replies):
        self.completions = FakeCompletions(replies)
        self.chat = SimpleNamespace(completions=self.completions)


def reply(content="", calls=()):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=list(calls) or None))])


def call(name, arguments, call_id=None):
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return SimpleNamespace(id=call_id or f"id-{name}",
                           function=SimpleNamespace(name=name, arguments=arguments))


@pytest.fixture
def settings(tmp_path):
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps(NOTES, ensure_ascii=False), encoding="utf-8")
    return Settings(model="test-model", base_url="http://localhost:1234/v1",
                    data_dir=tmp_path / "data", fixtures=fixtures)


def open_saver(settings):
    settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.checkpoint_path, check_same_thread=False)
    return conn, SqliteSaver(conn)


def run_graph(settings, client, question="How do I upgrade the cluster?", thread_id="t1"):
    conn, saver = open_saver(settings)
    graph = build_graph(settings, client, saver)
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"question": question}, config)
    return result, graph, config, conn


def tags_of(settings, note_id):
    notes = json.loads(settings.notes_path.read_text(encoding="utf-8"))
    return next(n["tags"] for n in notes if n["id"] == note_id)


def audit_events(settings):
    lines = settings.audit_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["event"] for line in lines]


def test_question_answered_via_search_then_get_note(settings):
    client = FakeClient([
        reply(calls=[call("search_notes", {"query": "proxmox cluster upgrade"})]),
        reply(calls=[call("get_note", {"note_id": "note-002"})]),
        reply(content="Upgrade one node at a time [note-002]."),
    ])
    result, _, _, conn = run_graph(settings, client)
    conn.close()
    assert result["error"] == ""
    assert result["answer"] == "Upgrade one node at a time [note-002]."
    assert result["sources"] == ["note-002"]
    assert len(client.completions.sent) == 3
    tool_messages = [m for m in client.completions.sent[2] if m["role"] == "tool"]
    assert "Proxmox cluster upgrade" in tool_messages[1]["content"]


def test_fake_email_in_question_and_note_never_reaches_model(settings):
    client = FakeClient([
        reply(calls=[call("get_note", {"note_id": "note-002"})]),
        reply(content="Email the owner [note-002]."),
    ])
    result, _, _, conn = run_graph(
        settings, client, question="Write to someone@example.com about the cluster")
    conn.close()
    sent = json.dumps(client.completions.sent)
    assert "someone@example.com" not in sent
    assert "[EMAIL]" in sent
    assert "someone@example.com" not in settings.audit_path.read_text(encoding="utf-8")
    assert result["sources"] == ["note-002"]


def test_write_does_not_run_before_approval(settings):
    before = tags_of(settings, "note-001")
    client = FakeClient([
        reply(calls=[call("update_note_tags", {"note_id": "note-001", "tags": ["bread"]})]),
    ])
    result, _, _, conn = run_graph(settings, client, question="Tag the starter note as bread")
    conn.close()
    assert result["__interrupt__"][0].value["new_tags"] == ["bread"]
    assert tags_of(settings, "note-001") == before


def test_no_leaves_file_unchanged_and_model_sees_rejection(settings):
    before = tags_of(settings, "note-001")
    client = FakeClient([
        reply(calls=[call("update_note_tags", {"note_id": "note-001", "tags": ["bread"]})]),
        reply(content="Left the tags unchanged."),
    ])
    _, graph, config, conn = run_graph(settings, client, question="Tag the starter as bread")
    result = graph.invoke(Command(resume="no"), config)
    conn.close()
    assert tags_of(settings, "note-001") == before
    assert result["error"] == ""
    assert result["answer"] == "Left the tags unchanged."
    rejection = [m for m in client.completions.sent[1]
                 if m["role"] == "tool" and "rejected" in m["content"]]
    assert len(rejection) == 1


def test_yes_writes_tags(settings):
    client = FakeClient([
        reply(calls=[call("update_note_tags", {"note_id": "note-001", "tags": ["bread"]})]),
        reply(content="Tags updated."),
    ])
    _, graph, config, conn = run_graph(settings, client, question="Tag the starter as bread")
    result = graph.invoke(Command(resume="yes"), config)
    conn.close()
    assert tags_of(settings, "note-001") == ["bread"]
    assert result["answer"] == "Tags updated."
    assert result["error"] == ""


def test_paused_approval_survives_new_graph_and_connection(settings):
    client = FakeClient([
        reply(calls=[call("update_note_tags", {"note_id": "note-001", "tags": ["bread"]})]),
    ])
    _, _, _, conn = run_graph(settings, client, question="Tag the starter as bread")
    conn.close()  # drop the first graph and connection entirely

    conn2, saver2 = open_saver(settings)
    client2 = FakeClient([reply(content="Tags updated.")])
    graph2 = build_graph(settings, client2, saver2)
    result = graph2.invoke(Command(resume="yes"), {"configurable": {"thread_id": "t1"}})
    conn2.close()
    assert tags_of(settings, "note-001") == ["bread"]
    assert result["answer"] == "Tags updated."


@pytest.mark.parametrize("bad_call", [
    call("delete_note", {"note_id": "note-001"}),
    call("get_note", "{not json"),
    call("get_note", {"note_id": "note-001", "extra": 1}),
    call("get_note", {"note_id": 1}),
    call("update_note_tags", {"note_id": "note-001", "tags": "bread"}),
    call("update_note_tags", {"note_id": "note-001", "tags": [1]}),
])
def test_invalid_tool_call_stops_run_without_write(settings, bad_call):
    before = tags_of(settings, "note-001")
    client = FakeClient([reply(calls=[bad_call])])
    result, _, _, conn = run_graph(settings, client)
    conn.close()
    assert result["error"] != ""
    assert "__interrupt__" not in result
    assert tags_of(settings, "note-001") == before
    assert len(client.completions.sent) == 1


def test_one_invalid_call_in_batch_blocks_valid_write(settings):
    before = tags_of(settings, "note-001")
    client = FakeClient([reply(calls=[
        call("update_note_tags", {"note_id": "note-001", "tags": ["bread"]}, "a"),
        call("get_note", {"note_id": 7}, "b"),
    ])])
    result, _, _, conn = run_graph(settings, client)
    conn.close()
    assert result["error"] != ""
    assert "__interrupt__" not in result
    assert tags_of(settings, "note-001") == before


def test_empty_reply_is_an_error(settings):
    client = FakeClient([reply(content="   ")])
    result, _, _, conn = run_graph(settings, client)
    conn.close()
    assert result["error"] != ""
    assert result["answer"] == ""


def test_model_call_limit_stops_run(settings):
    search = call("search_notes", {"query": "cluster"})
    client = FakeClient([reply(calls=[search]) for _ in range(20)])
    result, _, _, conn = run_graph(settings, client)
    conn.close()
    assert "10 model calls" in result["error"]
    assert len(client.completions.sent) == 10


def test_unknown_note_id_is_recoverable(settings):
    client = FakeClient([
        reply(calls=[call("get_note", {"note_id": "note-999"})]),
        reply(content="No such note."),
    ])
    result, _, _, conn = run_graph(settings, client)
    conn.close()
    assert result["error"] == ""
    assert result["sources"] == []
    assert "Unknown note id" in client.completions.sent[1][-1]["content"]


def test_audit_log_has_every_governed_event(settings):
    client = FakeClient([
        reply(calls=[call("update_note_tags", {"note_id": "note-001", "tags": ["bread"]})]),
        reply(content="Tags updated."),
    ])
    _, graph, config, conn = run_graph(settings, client, question="Tag the starter as bread")
    graph.invoke(Command(resume="yes"), config)
    conn.close()
    events = set(audit_events(settings))
    assert {"request", "tool_call", "tool_result", "approval_requested",
            "approval_decision", "answer"} <= events


def test_other_resume_value_interrupts_again_until_yes(settings):
    client = FakeClient([
        reply(calls=[call("update_note_tags", {"note_id": "note-001", "tags": ["bread"]})]),
        reply(content="Tags updated."),
    ])
    _, graph, config, conn = run_graph(settings, client, question="Tag the starter as bread")
    again = graph.invoke(Command(resume="maybe"), config)
    assert "__interrupt__" in again
    assert tags_of(settings, "note-001") == ["cooking"]
    result = graph.invoke(Command(resume="yes"), config)
    conn.close()
    assert tags_of(settings, "note-001") == ["bread"]
    assert result["answer"] == "Tags updated."


def test_raw_question_is_never_written_to_the_checkpoint(settings):
    conn, saver = open_saver(settings)
    graph = build_graph(settings, FakeClient([reply(content="ok")]), saver)
    graph.invoke(start_input("mail someone@example.com"), {"configurable": {"thread_id": "t1"}})
    conn.close()
    files = settings.checkpoint_path.parent.glob("checkpoints.sqlite*")
    saved = b"".join(path.read_bytes() for path in files)
    assert b"[EMAIL]" in saved and b"someone@example.com" not in saved


def test_search_result_lists_hits_then_tells_the_model_to_read_them(settings):
    client = FakeClient([
        reply(calls=[call("search_notes", {"query": "cluster"})]),
        reply(calls=[call("search_notes", {"query": "zzzz"})]),
        reply("Nothing found."),
    ])
    result, *_, conn = run_graph(settings, client)
    conn.close()
    found, nothing = [m["content"] for m in result["messages"] if m["role"] == "tool"]
    hits, _ = json.JSONDecoder().raw_decode(found)
    assert [hit["id"] for hit in hits] == ["note-002"]
    assert found.endswith(SEARCH_HINT)
    assert nothing == "[]"


def test_a_note_names_the_search_hits_that_are_still_unread(settings):
    client = FakeClient([
        reply(calls=[call("get_note", {"note_id": "note-002"})]),  # no search yet
        reply(calls=[call("search_notes", {"query": "cluster starter"})]),
        reply(calls=[call("get_note", {"note_id": "note-002"})]),
        reply(calls=[call("get_note", {"note_id": "note-001"})]),
        reply("Both [note-001] [note-002]."),
    ])
    result, *_, conn = run_graph(settings, client)
    conn.close()
    unasked, _, first, second = [m["content"] for m in result["messages"] if m["role"] == "tool"]
    assert "have not read" not in unasked
    assert first.endswith(UNREAD_HINT.format(ids="note-001"))
    assert "have not read" not in second


def test_notes_read_in_one_batch_get_no_unread_line(settings):
    client = FakeClient([
        reply(calls=[call("search_notes", {"query": "cluster starter"})]),
        reply(calls=[call("get_note", {"note_id": "note-002"}, "a"),
                     call("get_note", {"note_id": "note-001"}, "b")]),
        reply("Both [note-001] [note-002]."),
    ])
    result, *_, conn = run_graph(settings, client)
    conn.close()
    assert not any("have not read" in m["content"] for m in result["messages"] if m["role"] == "tool")
