import dataclasses
import http.client
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import tools, web
from agent.config import Settings
from agent.ingest import ingest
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


def fake_download(url, workdir):
    media = Path(workdir) / "audio.webm"
    media.write_bytes(b"not really audio")
    return media, {"title": "A talk", "uploader": "Jane", "description": "Line one."}


def _no_ingest(settings, url, *, mode=None, progress=print):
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


def wait_for_jobs(port, job_ids, timeout=10.0):
    """Poll /api/jobs until every listed job is done or failed; return them by id."""
    deadline = time.monotonic() + timeout
    while True:
        jobs = {j["id"]: j for j in api(port, "GET", "/api/jobs")[1]["jobs"]}
        if all(jobs[i]["status"] in ("done", "error") for i in job_ids) or time.monotonic() > deadline:
            return jobs
        time.sleep(0.05)


def test_ingest_text_queues_video_links_and_ignores_the_rest(started, settings):
    seen = []

    def fake_ingest(cfg, url, *, mode=None, progress=print):
        progress("transcribing")
        seen.append(url)
        return "note-003"

    _, port = started(ingest_fn=fake_ingest)
    status, created = api(port, "POST", "/api/ingest",
                          {"text": "see https://youtu.be/abc123 and https://evil.example/x"})
    assert status == 200
    assert [j["url"] for j in created["jobs"]] == ["https://www.youtube.com/watch?v=abc123"]
    assert created["skipped"] == [] and created["remaining"] == [] and created["ignored"] == 1

    jobs = wait_for_jobs(port, [created["jobs"][0]["id"]])
    assert jobs[created["jobs"][0]["id"]]["status"] == "done"
    assert jobs[created["jobs"][0]["id"]]["note_id"] == "note-003"
    assert seen == ["https://www.youtube.com/watch?v=abc123"]
    events = [e["event"] for e in api(port, "GET", "/api/audit")[1]["events"]]
    assert "ingest" in events


def test_ingest_failure_is_reported_as_job_error(started, settings):
    def failing(cfg, url, *, mode=None, progress=print):
        raise RuntimeError("download failed")

    _, port = started(ingest_fn=failing)
    _, created = api(port, "POST", "/api/ingest", {"text": "https://youtu.be/abc123"})
    job_id = created["jobs"][0]["id"]
    job = wait_for_jobs(port, [job_id])[job_id]
    assert job["status"] == "error" and job["error"] == "download failed"


def quick_ingest(cfg, url, *, mode=None, progress=print):
    return "note-009"


def test_fifty_new_videos_are_queued_and_the_rest_remain_in_order(started, settings):
    _, port = started(ingest_fn=quick_ingest)
    links = [f"https://youtu.be/vid{i:03d}" for i in range(51)]
    status, created = api(port, "POST", "/api/ingest", {"text": "\n".join(links)})
    assert status == 200
    assert len(created["jobs"]) == 50
    assert created["remaining"] == [f"https://www.youtube.com/watch?v=vid{i:03d}" for i in range(50, 51)]
    assert [j["url"] for j in created["jobs"]][0] == "https://www.youtube.com/watch?v=vid000"


def test_saved_video_is_skipped_and_redo_replaces_its_note(started, settings):
    tools.add_or_replace_note(settings.notes_path, source="Source: https://youtu.be/abc123", title="Old",
                              text="Source: https://youtu.be/abc123\nUploader: \n\nold",
                              transcript="old", tags=["youtube"])
    tools.update_note_tags(settings.notes_path, "note-003", ["cooking"])
    _, port = started(ingest_fn=lambda cfg, url, *, mode=None, progress=print: ingest(
        cfg, url, mode="whisper", download=fake_download, transcribe=lambda p, s, progress=print: "new text",
        progress=progress))  # whisper: no network for captions

    link = "https://www.youtube.com/watch?v=abc123&feature=share"
    _, skipped = api(port, "POST", "/api/ingest", {"text": link})
    assert skipped["jobs"] == [] and skipped["skipped"] == [
        {"url": "https://www.youtube.com/watch?v=abc123", "note_id": "note-003"}]

    _, redone = api(port, "POST", "/api/ingest", {"text": link, "redo": True})
    assert len(redone["jobs"]) == 1 and redone["skipped"] == []
    job_id = redone["jobs"][0]["id"]
    assert wait_for_jobs(port, [job_id])[job_id]["note_id"] == "note-003"
    notes = json.loads(settings.notes_path.read_text(encoding="utf-8"))
    assert [n["id"] for n in notes] == ["note-001", "note-002", "note-003"]
    assert notes[2]["tags"] == ["cooking"] and notes[2]["transcript"] == "new text"


def test_videos_already_queued_are_skipped_and_do_not_use_up_the_limit(started, settings):
    def stuck(cfg, url, *, mode=None, progress=print):
        threading.Event().wait()  # the first job never finishes in this test

    _, port = started(ingest_fn=stuck)
    _, first = api(port, "POST", "/api/ingest", {"text": "https://youtu.be/aaa111"})
    assert len(first["jobs"]) == 1
    links = ["https://youtu.be/aaa111"] + [f"https://youtu.be/new{i:03d}" for i in range(51)]
    _, again = api(port, "POST", "/api/ingest", {"text": "\n".join(links)})
    assert again["skipped"] == [{"url": "https://www.youtube.com/watch?v=aaa111", "note_id": None}]
    assert len(again["jobs"]) == 50  # the skipped link does not use up one of the 50
    assert again["remaining"] == ["https://www.youtube.com/watch?v=new050"]


def test_body_limit_for_ingest_is_1_mb(started, settings):
    _, port = started(ingest_fn=quick_ingest)
    big = "chat text " * 60000 + " https://youtu.be/abc123"  # about 600 KB
    assert api(port, "POST", "/api/ingest", {"text": big})[0] == 200
    raw = b"{" + b" " * (1024 * 1024) + b"}"
    status, body, _ = request(port, "POST", "/api/ingest", raw=raw,
                              headers={"Content-Type": "application/json"})
    assert status == 413 and "error" in body


def test_queue_survives_a_restart_and_runs_again_in_order(started, settings):
    def stuck(cfg, url, *, mode=None, progress=print):
        threading.Event().wait()  # the server stops while this job runs

    server, port = started(ingest_fn=stuck)
    _, created = api(port, "POST", "/api/ingest",
                     {"text": "https://youtu.be/aaa111 https://youtu.be/bbb222 https://youtu.be/ccc333"})
    assert len(created["jobs"]) == 3
    server.shutdown()
    server.server_close()
    saved = json.loads(settings.jobs_path.read_text(encoding="utf-8"))
    assert [j["status"] for j in saved] == ["running", "queued", "queued"]

    seen = []

    def recording(cfg, url, *, mode=None, progress=print):
        seen.append(url)
        return "note-009"

    _, port2 = started(ingest_fn=recording)
    ids = [j["id"] for j in created["jobs"]]
    jobs = wait_for_jobs(port2, ids)
    assert [jobs[i]["status"] for i in ids] == ["done", "done", "done"]
    assert seen == [j["url"] for j in created["jobs"]]


def test_corrupt_jobs_file_does_not_stop_the_server(started, settings):
    settings.jobs_path.parent.mkdir(parents=True, exist_ok=True)
    settings.jobs_path.write_text("{not json", encoding="utf-8")
    _, port = started(ingest_fn=quick_ingest)
    assert api(port, "GET", "/api/jobs") == (200, {"jobs": []})
    status, created = api(port, "POST", "/api/ingest", {"text": "https://youtu.be/abc123"})
    assert status == 200 and len(created["jobs"]) == 1


def test_finished_jobs_are_capped_at_the_newest_200(started, settings):
    settings.jobs_path.parent.mkdir(parents=True, exist_ok=True)
    old = [{"id": f"j{i:03d}", "url": f"https://youtu.be/v{i:03d}", "status": "done", "progress": "done",
            "note_id": "note-001", "error": ""} for i in range(205)]
    settings.jobs_path.write_text(json.dumps(old), encoding="utf-8")
    _, port = started()
    jobs = api(port, "GET", "/api/jobs")[1]["jobs"]
    assert len(jobs) == 200
    assert jobs[0]["id"] == "j204" and jobs[-1]["id"] == "j005"  # newest first


def test_ingest_rejects_bad_fields(started):
    _, port = started()
    assert api(port, "POST", "/api/ingest", {"text": 5})[0] == 400
    assert api(port, "POST", "/api/ingest", {"text": "x", "redo": "yes"})[0] == 400
    assert api(port, "POST", "/api/ingest", {"urls": ["https://youtu.be/x"]})[0] == 400


def test_notes_and_status_views(started, settings):
    _, port = started()
    _, listing = api(port, "GET", "/api/notes")
    assert [n["id"] for n in listing["notes"]] == ["note-001", "note-002"]
    proxmox = listing["notes"][1]
    assert proxmox["has_transcript"] is True and proxmox["source"] == "note"
    assert api(port, "GET", "/api/notes/missing")[0] == 404
    _, status = api(port, "GET", "/api/status")
    assert status == {"model": "test-model", "model_server_ok": False, "notes": 2, "transcript_mode": "captions"}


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
    lines.insert(2, "Transcript: whisper")
    assert _preview(chr(10).join(lines)) == "Real text"


def test_question_is_redacted_before_it_reaches_the_checkpoint(started, monkeypatch):
    import agent.web as web

    seen = []
    real = web.start_input
    monkeypatch.setattr(web, "start_input", lambda q: seen.append(real(q)) or seen[-1])
    app, port = started()
    api(port, "POST", "/api/ask", {"question": "mail someone@example.com about bread"})
    assert seen == [{"question": "mail [EMAIL] about bread"}]


# ---- transcript source: captions or whisper ------------------------------

def caption_reply(text):
    return lambda url, progress=print: ({"title": "A talk", "uploader": "Jane", "description": ""},
                                        ("captions (automatic)", [(0.0, text)]))


def test_job_mode_is_chosen_per_request_and_defaults_to_the_setting(started, settings):
    seen = []

    def recording(cfg, url, *, mode=None, progress=print):
        seen.append(mode)
        return "note-009"

    _, port = started(ingest_fn=recording)
    _, first = api(port, "POST", "/api/ingest", {"text": "https://youtu.be/aaa111", "mode": "whisper"})
    assert first["jobs"][0]["mode"] == "whisper"
    wait_for_jobs(port, [first["jobs"][0]["id"]])
    _, second = api(port, "POST", "/api/ingest", {"text": "https://youtu.be/bbb222"})
    assert second["jobs"][0]["mode"] == "captions"  # TRANSCRIPT_MODE default in these settings
    wait_for_jobs(port, [second["jobs"][0]["id"]])
    assert seen == ["whisper", "captions"]
    assert api(port, "POST", "/api/ingest", {"text": "https://youtu.be/ccc333", "mode": "bogus"})[0] == 400
    assert api(port, "POST", "/api/ingest", {"text": "https://youtu.be/ccc333", "mode": 1})[0] == 400
    saved = json.loads(settings.jobs_path.read_text(encoding="utf-8"))
    assert [j["mode"] for j in saved] == ["whisper", "captions"]  # saved in queue order


def test_status_reports_the_transcript_mode_from_settings(started, settings):
    _, port = started(cfg=dataclasses.replace(settings, transcript_mode="whisper"))
    assert api(port, "GET", "/api/status")[1]["transcript_mode"] == "whisper"


def test_captions_result_and_whisper_fallback_are_recorded_on_the_job(started, settings):
    downloads = []

    def download(url, workdir):
        downloads.append(url)
        return fake_download(url, workdir)

    def no_captions(url, progress=print):
        return {"title": "Reel", "uploader": "u", "description": ""}, None

    def ingest_with(captions):
        return lambda cfg, url, *, mode=None, progress=print: ingest(
            cfg, url, mode=mode, download=download, captions=captions,
            transcribe=lambda p, s, progress=print: "whisper words", progress=progress)

    _, port = started(ingest_fn=ingest_with(caption_reply("cap one")))
    _, created = api(port, "POST", "/api/ingest", {"text": "https://youtu.be/aaa111"})
    job_id = created["jobs"][0]["id"]
    job = wait_for_jobs(port, [job_id])[job_id]
    assert job["status"] == "done" and job["transcript"] == "captions (automatic)"
    assert downloads == []  # captions found: no audio was downloaded

    _, port = started(ingest_fn=ingest_with(no_captions))
    _, created = api(port, "POST", "/api/ingest", {"text": "https://youtu.be/bbb222"})
    job_id = created["jobs"][0]["id"]
    job = wait_for_jobs(port, [job_id])[job_id]
    assert job["status"] == "done" and job["mode"] == "captions" and job["transcript"] == "whisper"
    assert downloads == ["https://www.youtube.com/watch?v=bbb222"]


def test_restored_jobs_keep_their_mode_or_use_the_setting(started, settings):
    settings.jobs_path.parent.mkdir(parents=True, exist_ok=True)
    saved = [
        {"id": "j1", "url": "https://youtu.be/aaa111", "status": "done", "progress": "done",
         "note_id": "note-009", "error": "", "transcript": "whisper"},
        {"id": "j2", "url": "https://youtu.be/bbb222", "mode": "whisper", "status": "queued",
         "progress": "queued", "note_id": None, "error": ""},
        {"id": "j3", "url": "https://youtu.be/ccc333", "mode": "bogus", "status": "done",
         "progress": "done", "note_id": "note-009", "error": ""},
    ]
    settings.jobs_path.write_text(json.dumps(saved), encoding="utf-8")
    _, port = started(ingest_fn=quick_ingest)
    assert wait_for_jobs(port, ["j2"])["j2"]["status"] == "done"
    listing = {j["id"]: j for j in api(port, "GET", "/api/jobs")[1]["jobs"]}
    assert listing["j1"]["mode"] == "captions" and listing["j1"]["transcript"] == "whisper"
    assert listing["j2"]["mode"] == "whisper"  # saved mode is kept when the job runs again
    assert listing["j3"]["mode"] == "captions"  # not a known mode: the setting is used
