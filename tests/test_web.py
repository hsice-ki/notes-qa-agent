import http.client
import json
import threading
import time
from types import SimpleNamespace

import pytest

from agent import web
from agent.config import Settings
from agent.web import make_server

NOTES = [
    {"id": "note-001", "title": "Sourdough starter", "tags": ["cooking"],
     "text": "Feed the starter twice a day.", "transcript": ""},
    {"id": "note-002", "title": "Proxmox cluster upgrade", "tags": ["homelab"],
     "text": "Upgrade one node at a time.",
     "transcript": "Quorum needs two of three nodes online during the upgrade."},
]


class FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []

    def create(self, **kwargs):
        self.sent.append(kwargs["messages"])
        if not self.replies:
            raise AssertionError("model called more times than scripted")
        return self.replies.pop(0)


class FakeClient:
    def __init__(self, replies=()):
        self.completions = FakeCompletions(replies)
        self.chat = SimpleNamespace(completions=self.completions)


def reply(content="", calls=()):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=list(calls) or None))])


def call(name, arguments, call_id="id-1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))


def write_call(tags):
    return call("update_note_tags", {"note_id": "note-001", "tags": tags})


@pytest.fixture
def settings(tmp_path):
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps(NOTES), encoding="utf-8")
    return Settings(model="test-model", base_url="http://127.0.0.1:9/v1",
                    data_dir=tmp_path / "data", fixtures=fixtures, web_host="127.0.0.1")


@pytest.fixture
def started(settings):
    """Start servers on port 0 in threads; every one is shut down after the test."""
    running = []

    def start(client=None, ingest_fn=None, cfg=settings):
        server = make_server(cfg, client=client or FakeClient(), ingest_fn=ingest_fn or _no_ingest)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        running.append(server)
        return server, server.server_address[1]

    yield start
    for server in running:
        server.shutdown()
        server.server_close()
        server.app.close()


def _no_ingest(settings, url, *, progress=print):
    raise AssertionError("ingest should not run in this test")


def request(port, method, path, body=None, headers=None, raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    head = {"Host": f"127.0.0.1:{port}"}
    payload = raw
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        head["Content-Type"] = "application/json"
    if payload is not None:
        head["Content-Length"] = str(len(payload))
    head.update(headers or {})
    conn.request(method, path, body=payload, headers=head)
    reply_ = conn.getresponse()
    data = reply_.read()
    conn.close()
    ctype = reply_.getheader("Content-Type", "")
    parsed = json.loads(data) if ctype.startswith("application/json") else data
    return reply_.status, parsed, reply_


def api(port, method, path, body=None):
    status, parsed, _ = request(port, method, path, body)
    return status, parsed


def search_then_answer(answer):
    return [
        reply(calls=[call("search_notes", {"query": "proxmox cluster"})]),
        reply(calls=[call("get_note", {"note_id": "note-002"}, "id-get")]),
        reply(content=answer),
    ]


def test_ask_returns_cited_answer(started):
    _, port = started(FakeClient(search_then_answer("Upgrade one node at a time [note-002].")))
    status, result = api(port, "POST", "/api/ask", {"question": "How do I upgrade the cluster?"})
    assert status == 200
    assert result["status"] == "done"
    assert result["answer"] == "Upgrade one node at a time [note-002]."
    assert result["sources"] == [{"id": "note-002", "title": "Proxmox cluster upgrade"}]
    assert result["thread_id"] and result["error"] == ""


def test_approval_yes_writes_and_no_leaves_file(started, settings):
    server, port = started(FakeClient([reply(calls=[write_call(["bread"])])]))
    _, first = api(port, "POST", "/api/ask", {"question": "Tag the starter as bread"})
    assert first["status"] == "approval"
    assert first["proposal"]["new_tags"] == ["bread"]
    assert first["proposal"]["current_tags"] == ["cooking"]
    _, notes = api(port, "GET", "/api/notes/note-001")
    assert notes["tags"] == ["cooking"]  # nothing written before the decision

    server.app.client.completions.replies.append(reply(content="Left the tags alone."))
    status, decided = api(port, "POST", "/api/decision", {"thread_id": first["thread_id"], "decision": "no"})
    assert status == 200 and decided["status"] == "done"
    assert api(port, "GET", "/api/notes/note-001")[1]["tags"] == ["cooking"]


def test_approval_yes_writes_tags_and_audits(started, settings):
    _, port = started(FakeClient([reply(calls=[write_call(["bread"])]), reply(content="Tags updated.")]))
    _, first = api(port, "POST", "/api/ask", {"question": "Tag the starter as bread"})
    status, decided = api(port, "POST", "/api/decision", {"thread_id": first["thread_id"], "decision": "yes"})
    assert status == 200 and decided["status"] == "done"
    assert api(port, "GET", "/api/notes/note-001")[1]["tags"] == ["bread"]
    events = [e["event"] for e in api(port, "GET", "/api/audit?limit=100")[1]["events"]]
    assert {"approval_requested", "approval_decision", "tool_call", "tool_result"} <= set(events)


def test_tags_proposal_goes_through_approval_gate(started, settings):
    _, port = started()
    status, proposal = api(port, "POST", "/api/tags", {"note_id": "note-001", "tags": ["bread", "bread", "starter"]})
    assert status == 200
    assert proposal["status"] == "approval"
    assert proposal["proposal"] == {"note_id": "note-001", "title": "Sourdough starter",
                                    "current_tags": ["cooking"], "new_tags": ["bread", "starter"]}
    assert api(port, "GET", "/api/notes/note-001")[1]["tags"] == ["cooking"]
    assert "approval_requested" in [e["event"] for e in api(port, "GET", "/api/audit")[1]["events"]]

    status, done = api(port, "POST", "/api/decision", {"thread_id": proposal["thread_id"], "decision": "yes"})
    assert status == 200 and done["status"] == "done"
    assert done["answer"] == "Tags updated."
    assert api(port, "GET", "/api/notes/note-001")[1]["tags"] == ["bread", "starter"]


def test_tags_rejected_writes_nothing(started, settings):
    _, port = started()
    _, proposal = api(port, "POST", "/api/tags", {"note_id": "note-001", "tags": ["bread"]})
    api(port, "POST", "/api/decision", {"thread_id": proposal["thread_id"], "decision": "no"})
    assert api(port, "GET", "/api/notes/note-001")[1]["tags"] == ["cooking"]


def test_double_decision_returns_409(started):
    _, port = started(FakeClient([reply(calls=[write_call(["bread"])]), reply(content="Done.")]))
    _, first = api(port, "POST", "/api/ask", {"question": "Tag the starter as bread"})
    status, _ = api(port, "POST", "/api/decision", {"thread_id": first["thread_id"], "decision": "yes"})
    assert status == 200
    status, body = api(port, "POST", "/api/decision", {"thread_id": first["thread_id"], "decision": "yes"})
    assert status == 409
    assert "error" in body


def test_decision_for_unknown_thread_returns_409(started):
    _, port = started()
    status, body = api(port, "POST", "/api/decision", {"thread_id": "nope", "decision": "yes"})
    assert status == 409 and "error" in body


def test_pending_survives_a_new_server_instance(started, settings):
    _, port = started(FakeClient([reply(calls=[write_call(["bread"])])]))
    _, first = api(port, "POST", "/api/ask", {"question": "Tag the starter as bread"})
    assert first["status"] == "approval"

    _, port2 = started(FakeClient([reply(content="Tags updated.")]))  # fresh server, same data
    status, pending = api(port2, "GET", "/api/pending")
    assert status == 200
    assert [p["thread_id"] for p in pending["pending"]] == [first["thread_id"]]
    assert pending["pending"][0]["status"] == "approval"

    status, decided = api(port2, "POST", "/api/decision", {"thread_id": first["thread_id"], "decision": "yes"})
    assert decided["status"] == "done"
    assert api(port2, "GET", "/api/pending")[1]["pending"] == []


def test_bad_host_is_rejected(started):
    _, port = started()
    status, body, _ = request(port, "GET", "/api/status", headers={"Host": "evil.example"})
    assert status == 403 and "error" in body


def test_localhost_host_is_allowed(started):
    _, port = started()
    assert request(port, "GET", "/api/status", headers={"Host": f"localhost:{port}"})[0] == 200


def test_bad_origin_is_rejected_on_post(started):
    _, port = started()
    status, body, _ = request(port, "POST", "/api/ask", {"question": "hi"},
                              headers={"Origin": "https://evil.example"})
    assert status == 403 and "error" in body


def test_local_origin_is_allowed(started):
    _, port = started(FakeClient(search_then_answer("Upgrade [note-002].")))
    status, _, _ = request(port, "POST", "/api/ask", {"question": "upgrade the cluster"},
                           headers={"Origin": f"http://localhost:{port}"})
    assert status == 200


def test_non_json_post_is_rejected(started):
    _, port = started()
    status, body, _ = request(port, "POST", "/api/ask", raw=b"question=hi",
                              headers={"Content-Type": "text/plain", "Content-Length": "11"})
    assert status == 415 and "error" in body


def test_malformed_json_is_400_without_traceback(started):
    _, port = started()
    status, body, _ = request(port, "POST", "/api/ask", raw=b"{not json",
                              headers={"Content-Type": "application/json", "Content-Length": "9"})
    assert status == 400
    assert body == {"error": "body is not valid JSON"}


def test_oversized_body_is_413(started):
    _, port = started()
    raw = b"{" + b" " * (64 * 1024) + b"}"
    status, body, _ = request(port, "POST", "/api/ask", raw=raw,
                              headers={"Content-Type": "application/json"})
    assert status == 413 and "error" in body


def test_invalid_input_types_are_400(started):
    _, port = started()
    assert api(port, "POST", "/api/ask", {"question": 5})[0] == 400
    assert api(port, "POST", "/api/ask", {"question": "   "})[0] == 400
    assert api(port, "POST", "/api/decision", {"thread_id": "x", "decision": "maybe"})[0] == 400
    assert api(port, "POST", "/api/tags", {"note_id": "note-001", "tags": "bread"})[0] == 400
    assert api(port, "POST", "/api/ingest", {"urls": "https://youtu.be/x"})[0] == 400
    assert api(port, "GET", "/api/audit?limit=abc")[0] == 400


def test_security_headers_present(started):
    _, port = started()
    _, _, reply_ = request(port, "GET", "/api/status")
    assert reply_.getheader("Content-Security-Policy") == (
        "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
    assert reply_.getheader("X-Content-Type-Options") == "nosniff"
    assert reply_.getheader("Referrer-Policy") == "no-referrer"


@pytest.fixture
def static_dir(tmp_path, monkeypatch):
    folder = tmp_path / "static"
    (folder / "sub").mkdir(parents=True)
    (folder / "index.html").write_text("<!doctype html><p>home</p>", encoding="utf-8")
    (folder / "style.css").write_text("body{}", encoding="utf-8")
    (folder / "app.js").write_text("void 0", encoding="utf-8")
    (folder / "logo.svg").write_text("<svg/>", encoding="utf-8")
    (folder / "sub" / "x.png").write_bytes(b"\x89PNG")
    monkeypatch.setattr(web, "STATIC_DIR", folder)
    return folder


def test_static_index_and_content_types(started, static_dir):
    _, port = started()
    _, body, reply_ = request(port, "GET", "/")
    assert body == b"<!doctype html><p>home</p>"
    assert reply_.getheader("Content-Type").startswith("text/html")
    assert request(port, "GET", "/style.css")[2].getheader("Content-Type").startswith("text/css")
    assert request(port, "GET", "/app.js")[2].getheader("Content-Type").startswith("text/javascript")
    assert request(port, "GET", "/logo.svg")[2].getheader("Content-Type") == "image/svg+xml"
    assert request(port, "GET", "/sub/x.png")[2].getheader("Content-Type") == "image/png"


@pytest.mark.parametrize("path", [
    "/../pyproject.toml",
    "/..%2f..%2fpyproject.toml",
    "/%2e%2e/%2e%2e/agent/config.py",
    "/..%5c..%5cpyproject.toml",
    "/C:/Windows/win.ini",
    "/%00",
])
def test_path_traversal_is_404(started, static_dir, path):
    _, port = started()
    status, body, _ = request(port, "GET", path)
    assert status == 404
    assert b"[project]" not in body and b"ROOT" not in body


def test_ingest_job_runs_with_fake_ingest(started, settings):
    seen = []

    def fake_ingest(cfg, url, *, progress=print):
        progress("transcribing")
        seen.append(url)
        return "note-003"

    _, port = started(ingest_fn=fake_ingest)
    status, created = api(port, "POST", "/api/ingest",
                          {"urls": ["https://youtu.be/abc123", "https://evil.example/x"]})
    assert status == 200
    good, bad = created["jobs"]
    assert bad["status"] == "error" and bad["error"]  # rejected before queueing
    assert good["status"] in ("queued", "running", "done")

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        jobs = {j["id"]: j for j in api(port, "GET", "/api/jobs")[1]["jobs"]}
        if jobs[good["id"]]["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert jobs[good["id"]]["status"] == "done"
    assert jobs[good["id"]]["note_id"] == "note-003"
    assert jobs[bad["id"]]["status"] == "error"
    assert seen == ["https://youtu.be/abc123"]
    events = [e["event"] for e in api(port, "GET", "/api/audit")[1]["events"]]
    assert "ingest" in events and "error" in events


def test_ingest_failure_is_reported_as_job_error(started, settings):
    def failing(cfg, url, *, progress=print):
        raise RuntimeError("download failed")

    _, port = started(ingest_fn=failing)
    _, created = api(port, "POST", "/api/ingest", {"urls": ["https://youtu.be/abc123"]})
    job_id = created["jobs"][0]["id"]
    deadline = time.monotonic() + 10
    job = None
    while time.monotonic() < deadline:
        job = next(j for j in api(port, "GET", "/api/jobs")[1]["jobs"] if j["id"] == job_id)
        if job["status"] == "error":
            break
        time.sleep(0.05)
    assert job["status"] == "error" and job["error"] == "download failed"


def test_notes_and_status_views(started, settings):
    _, port = started()
    _, listing = api(port, "GET", "/api/notes")
    assert [n["id"] for n in listing["notes"]] == ["note-001", "note-002"]
    proxmox = listing["notes"][1]
    assert proxmox["has_transcript"] is True and proxmox["source"] == "note"
    assert api(port, "GET", "/api/notes/missing")[0] == 404
    _, status = api(port, "GET", "/api/status")
    assert status == {"model": "test-model", "model_server_ok": False, "notes": 2}


def test_model_server_ok_is_quick_and_false_when_down(started):
    _, port = started()  # base_url points at 127.0.0.1:9, which refuses connections
    started_at = time.monotonic()
    assert api(port, "GET", "/api/status")[1]["model_server_ok"] is False
    assert time.monotonic() - started_at < 5


def test_unknown_api_path_is_404_json(started):
    _, port = started()
    status, body, _ = request(port, "GET", "/api/nope")
    assert status == 404 and body == {"error": "not found"}


def test_preview_skips_import_header_lines():
    from agent.web import _preview

    lines = ["Source: https://youtu.be/x", "Uploader: Someone", "", "Real text"]
    assert _preview(chr(10).join(lines)) == "Real text"


def test_question_is_redacted_before_it_reaches_the_checkpoint(started, monkeypatch):
    import agent.web as web

    seen = []
    real = web.start_input
    monkeypatch.setattr(web, "start_input", lambda q: seen.append(real(q)) or seen[-1])
    app, port = started()
    api(port, "POST", "/api/ask", {"question": "mail someone@example.com about bread"})
    assert seen == [{"question": "mail [EMAIL] about bread"}]
