"""Local web backend: JSON API plus static files from agent/static/. Standard library HTTP only.

Security: requests must name localhost in Host (blocks DNS rebinding), and any Origin must be
localhost. POST bodies must be JSON and at most 64 KB. Errors are JSON, never tracebacks.
"""

import json
import queue
import threading
import traceback
import urllib.request
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

from langgraph.types import Command

from agent import audit
from agent.__main__ import make_client, open_checkpointer
from agent.config import TRANSCRIPT_MODES, Settings
from agent.graph import build_graph, start_input
from agent.ingest import extract_video_links, ingest, saved_transcript_label, saved_video_notes, video_key
from agent.nodes import WRITE_TOOL
from agent.redact import redact
from agent.tools import _write_atomic

STATIC_DIR = Path(__file__).resolve().parent / "static"
LOCAL_NAMES = frozenset({"127.0.0.1", "localhost"})
MAX_BODY = 64 * 1024
MAX_INGEST_BODY = 1024 * 1024  # a large paste of text with links
MAX_QUESTION = 2000
MAX_URLS = 50  # new videos queued per submission; the rest are returned as remaining
KEEP_FINISHED = 200  # finished jobs kept in jobs.json
ACTIVE_JOBS = ("queued", "running")
FINISHED_JOBS = ("done", "error")
MAX_TAGS = 20
MAX_TAG_LENGTH = 40
CSP = "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".ico": "image/x-icon",
}


class HTTPError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _str_field(body: dict, key: str, max_len: int) -> str:
    value = body.get(key)
    if not isinstance(value, str):
        raise HTTPError(400, f"{key} must be a string")
    value = value.strip()
    if not 1 <= len(value) <= max_len:
        raise HTTPError(400, f"{key} must be 1 to {max_len} characters")
    return value


def _str_list(body: dict, key: str, *, max_items: int, max_len: int, min_items: int) -> list[str]:
    value = body.get(key)
    if not isinstance(value, list):
        raise HTTPError(400, f"{key} must be a list")
    if not min_items <= len(value) <= max_items:
        raise HTTPError(400, f"{key} must have {min_items} to {max_items} items")
    items = []
    for item in value:
        if not isinstance(item, str) or not item.strip() or len(item.strip()) > max_len:
            raise HTTPError(400, f"each item in {key} must be a non-empty string up to {max_len} characters")
        items.append(item.strip())
    return items


def _host_of(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return urlsplit("//" + value.strip()).hostname
    except ValueError:
        return None


def _origin_of(value: str) -> str | None:
    try:
        return urlsplit(value.strip()).hostname
    except ValueError:
        return None


def _notes(settings: Settings) -> list[dict]:
    return json.loads(settings.notes_path.read_text(encoding="utf-8"))


def _source_of(note: dict) -> str:
    for tag in note.get("tags", []):
        if tag in ("youtube", "instagram", "notion"):
            return tag
    return "note"


def _preview(text: str) -> str:
    # Imported notes start with Source and Uploader lines; a preview shows what follows them.
    lines = [line for line in text.splitlines() if not line.startswith(("Source: ", "Uploader:", "Transcript: "))]
    return " ".join(" ".join(lines).split())[:180]


class _TagProposal:
    """Stands in for the model on /api/tags. It proposes one tag write, so the graph's own
    approval node does the write. No model is called."""

    def __init__(self, note_id: str, tags: list[str]):
        self.note_id, self.tags = note_id, tags
        self.chat = SimpleNamespace(completions=self)

    def create(self, *, messages, **_):
        if not any(m["role"] == "assistant" for m in messages):
            arguments = json.dumps({"note_id": self.note_id, "tags": self.tags})
            call = SimpleNamespace(id="tags-1", function=SimpleNamespace(name=WRITE_TOOL, arguments=arguments))
            message = SimpleNamespace(content="", tool_calls=[call])
        else:
            written = any(m["role"] == "tool" and m["content"].startswith("Updated tags") for m in messages)
            message = SimpleNamespace(content="Tags updated." if written else "No tags were changed.",
                                      tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _tag_question(note_id: str, tags: list[str]) -> str:
    return redact(f"Set the tags of {note_id} to: {', '.join(tags) or '(none)'}")


def _pending_payload(snapshot):
    for task in snapshot.tasks:
        for interrupt in task.interrupts:
            return interrupt.value
    return None


def _trim(jobs: list[dict]) -> list[dict]:
    """Keep every active job and the newest KEEP_FINISHED finished ones, in order."""
    finished = [j for j in jobs if j["status"] in FINISHED_JOBS]
    dropped = {j["id"] for j in finished[:-KEEP_FINISHED]}
    return [j for j in jobs if j["id"] not in dropped]


def _restore_jobs(path: Path, default_mode: str) -> tuple[list[dict], list[dict]]:
    """Jobs read from jobs.json, and the ones to run again in order. A missing or corrupt file means none.
    A job saved without a valid transcript mode uses default_mode."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], []
    if not isinstance(saved, list):
        return [], []
    jobs = []
    for item in saved:
        if not isinstance(item, dict) or not isinstance(item.get("url"), str):
            continue
        mode = item.get("mode")
        job = {"id": str(item.get("id") or uuid.uuid4().hex), "url": item["url"],
               "mode": mode if mode in TRANSCRIPT_MODES else default_mode,
               "status": item.get("status"), "progress": str(item.get("progress") or ""),
               "note_id": item.get("note_id"), "error": str(item.get("error") or ""),
               "transcript": str(item.get("transcript") or "")}
        if video_key(job["url"]) is None:  # revalidate: the file may have been edited by hand
            job.update(status="error", error="not a single-video YouTube or Instagram link", progress="")
        elif job["status"] in ACTIVE_JOBS:  # interrupted: starts over, in its original place
            job.update(status="queued", progress="queued", error="", note_id=None, transcript="")
        elif job["status"] not in FINISHED_JOBS:
            continue
        jobs.append(job)
    jobs = _trim(jobs)
    return jobs, [j for j in jobs if j["status"] == "queued"]  # in file order


class App:
    """Shared state: the graph lock, the model client, and the ingest job queue."""

    def __init__(self, settings: Settings, client, ingest_fn):
        self.settings = settings
        self.client = client
        self.ingest_fn = ingest_fn
        self.lock = threading.Lock()  # one graph run at a time
        self.jobs_lock = threading.Lock()
        self.queue: queue.Queue = queue.Queue()
        self.jobs, to_run = _restore_jobs(settings.jobs_path, settings.transcript_mode)
        for job in to_run:
            self.queue.put(job)
        self.worker = threading.Thread(target=self._work, daemon=True, name="ingest-worker")
        self.worker.start()

    def close(self) -> None:
        self.queue.put(None)

    @contextmanager
    def _graph(self, client):
        conn, saver = open_checkpointer(self.settings)
        try:
            yield build_graph(self.settings, client, saver)
        finally:
            conn.close()

    def _titles(self) -> dict[str, str]:
        return {n["id"]: n["title"] for n in _notes(self.settings)}

    def _from_invoke(self, thread_id: str, result: dict) -> dict:
        titles = self._titles()
        base = {"thread_id": thread_id, "question": result.get("question", ""), "answer": "",
                "sources": [], "error": "", "proposal": None}
        if result.get("__interrupt__"):
            return base | {"status": "approval", "proposal": self._proposal(result["__interrupt__"][0].value, titles)}
        if result.get("error"):
            return base | {"status": "error", "error": result["error"]}
        sources = [{"id": n, "title": titles.get(n, "")} for n in result.get("sources", [])]
        return base | {"status": "done", "answer": result["answer"], "sources": sources}

    def _proposal(self, payload: dict, titles: dict[str, str]) -> dict:
        return {"note_id": payload["note_id"], "title": titles.get(payload["note_id"], ""),
                "current_tags": payload["current_tags"], "new_tags": payload["new_tags"]}

    def ask(self, question: str) -> dict:
        thread_id = str(uuid.uuid4())
        with self.lock, self._graph(self.client) as graph:
            result = graph.invoke(start_input(question), {"configurable": {"thread_id": thread_id}})
        return self._from_invoke(thread_id, result)

    def decide(self, thread_id: str, decision: str) -> dict:
        config = {"configurable": {"thread_id": thread_id}}
        with self.lock:
            with self._graph(self.client) as graph:
                snapshot = graph.get_state(config)
            payload = _pending_payload(snapshot)
            if payload is None:
                raise HTTPError(409, "thread is not waiting for approval")
            # A tag proposal from /api/tags finishes without the model; anything else resumes the model.
            client = self.client
            if snapshot.values.get("question") == _tag_question(payload["note_id"], payload["new_tags"]):
                client = _TagProposal(payload["note_id"], payload["new_tags"])
            with self._graph(client) as graph:
                result = graph.invoke(Command(resume=decision), config)
        return self._from_invoke(thread_id, result)

    def propose_tags(self, note_id: str, tags: list[str]) -> dict:
        thread_id = str(uuid.uuid4())
        question = _tag_question(note_id, tags)
        with self.lock, self._graph(_TagProposal(note_id, tags)) as graph:
            result = graph.invoke(start_input(question), {"configurable": {"thread_id": thread_id}})
        return self._from_invoke(thread_id, result)

    def pending(self) -> dict:
        titles = self._titles()
        conn, saver = open_checkpointer(self.settings)
        try:
            graph = build_graph(self.settings, None, saver)  # no model call: only reads state
            threads = sorted({c.config["configurable"]["thread_id"] for c in saver.list(None)})
            found = []
            for thread_id in threads:
                snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
                payload = _pending_payload(snapshot)
                if payload is not None:
                    found.append({"thread_id": thread_id, "question": snapshot.values.get("question", ""),
                                  "status": "approval", "answer": "", "sources": [], "error": "",
                                  "proposal": self._proposal(payload, titles)})
        finally:
            conn.close()
        return {"pending": found}

    # Ingest jobs: one worker thread, sequential. The job list is saved to jobs.json.

    def _save_jobs(self) -> None:
        """Caller holds jobs_lock. A failed write is logged; the list stays in memory."""
        self.jobs = _trim(self.jobs)
        try:
            self.settings.jobs_path.parent.mkdir(parents=True, exist_ok=True)
            _write_atomic(self.settings.jobs_path, self.jobs)
        except OSError:
            traceback.print_exc()

    def _update(self, job: dict, **fields) -> None:
        with self.jobs_lock:
            job.update(fields)
            if "status" in fields:
                self._save_jobs()

    def submit_ingest(self, text: str, redo: bool, mode: str) -> dict:
        urls, ignored = extract_video_links(text)
        saved = saved_video_notes(self.settings.notes_path)
        queued, skipped, remaining = [], [], []
        with self.jobs_lock:
            active = {video_key(j["url"]) for j in self.jobs if j["status"] in ACTIVE_JOBS}
            for url in urls:
                key = video_key(url)
                if key in active:
                    skipped.append({"url": url, "note_id": None})
                elif not redo and key in saved:
                    skipped.append({"url": url, "note_id": saved[key]})
                elif len(queued) >= MAX_URLS:
                    remaining.append(url)
                else:
                    job = {"id": uuid.uuid4().hex, "url": url, "mode": mode, "status": "queued",
                           "progress": "queued", "note_id": None, "error": "", "transcript": ""}
                    self.jobs.append(job)
                    self.queue.put(job)
                    queued.append(dict(job))
                    active.add(key)
            if queued:
                self._save_jobs()
        return {"jobs": queued, "skipped": skipped, "ignored": ignored, "remaining": remaining}

    def list_jobs(self) -> dict:
        with self.jobs_lock:
            return {"jobs": [dict(j) for j in reversed(self.jobs)]}

    def _work(self) -> None:
        while True:
            job = self.queue.get()
            if job is None:
                return
            try:
                self._update(job, status="running", progress="starting")
                note_id = self.ingest_fn(self.settings, job["url"], mode=job["mode"],
                                         progress=lambda text: self._update(job, progress=text))
                audit.log(self.settings.audit_path, "ingest", url=job["url"], note_id=note_id)
                transcript = saved_transcript_label(self.settings.notes_path, note_id)
                self._update(job, status="done", note_id=note_id, progress="done", transcript=transcript)
            except Exception as exc:  # the worker must survive one bad job
                message = redact(str(exc) or type(exc).__name__)
                audit.log(self.settings.audit_path, "error", url=job["url"], message=message)
                self._update(job, status="error", error=message, progress="")

    # Read-only views.

    def status(self) -> dict:
        return {"model": self.settings.model, "model_server_ok": self._model_ok(),
                "notes": len(_notes(self.settings)), "transcript_mode": self.settings.transcript_mode}

    def _model_ok(self) -> bool:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # local server: no proxy
        try:
            with opener.open(self.settings.base_url.rstrip("/") + "/models", timeout=2) as reply:
                return reply.status == 200
        except Exception:
            return False

    def notes(self) -> dict:
        return {"notes": [
            {"id": n["id"], "title": n["title"], "tags": n["tags"], "source": _source_of(n),
             "has_transcript": bool(n.get("transcript", "").strip()),
             "preview": _preview(n["text"])}
            for n in _notes(self.settings)
        ]}

    def note(self, note_id: str) -> dict:
        for n in _notes(self.settings):
            if n["id"] == note_id:
                first = n["text"].split("\n", 1)[0]
                url = first[len("Source: "):] if first.startswith("Source: ") else None
                return {"id": n["id"], "title": n["title"], "tags": n["tags"], "source": _source_of(n),
                        "url": url, "text": n["text"], "transcript": n.get("transcript", ""),
                        "transcript_captions": n.get("transcript_captions", ""),
                        "transcript_whisper": n.get("transcript_whisper", "")}
        raise HTTPError(404, "note not found")

    def audit_events(self, limit: int) -> dict:
        path = self.settings.audit_path
        if not path.exists():
            return {"events": []}
        events = []
        for line in reversed(path.read_text(encoding="utf-8").splitlines()):
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
            if len(events) >= limit:
                break
        return {"events": events}


class Handler(BaseHTTPRequestHandler):
    server_version = "notes-qa"
    sys_version = ""
    timeout = 30  # seconds before an idle or stalled connection is dropped

    @property
    def app(self) -> App:
        return self.server.app

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        self._body_read = False
        try:
            self._check_host_origin()
            parts = urlsplit(self.path)
            if method == "GET" and parts.path.startswith("/api/"):
                self._get_api(parts.path, parse_qs(parts.query))
            elif method == "GET":
                self._static(parts.path)
            elif parts.path.startswith("/api/"):
                self._post_api(parts.path)
            else:
                raise HTTPError(404, "not found")
        except HTTPError as exc:
            self._drain()
            self._send_json(exc.status, {"error": exc.message})
        except Exception:
            traceback.print_exc()  # server log only; the client gets a generic message
            self._send_json(500, {"error": "internal error"})

    def _check_host_origin(self) -> None:
        if _host_of(self.headers.get("Host")) not in LOCAL_NAMES:
            raise HTTPError(403, "host not allowed")
        origin = self.headers.get("Origin")
        if origin is not None and _origin_of(origin) not in LOCAL_NAMES:
            raise HTTPError(403, "origin not allowed")

    def _json_body(self, limit: int = MAX_BODY) -> dict:
        ctype = self.headers.get("Content-Type", "")
        if ctype.split(";", 1)[0].strip().lower() != "application/json":
            raise HTTPError(415, "Content-Type must be application/json")
        length = self.headers.get("Content-Length", "")
        if not length.isdigit():
            raise HTTPError(411, "Content-Length is required")
        if int(length) > limit:
            raise HTTPError(413, f"body is larger than {limit // 1024} KB")
        raw = self.rfile.read(int(length))
        self._body_read = True
        try:
            body = json.loads(raw)
        except ValueError:
            raise HTTPError(400, "body is not valid JSON") from None
        if not isinstance(body, dict):
            raise HTTPError(400, "body must be a JSON object")
        return body

    def _drain(self) -> None:
        # Read what the client sent before answering, so the error reaches it intact.
        length = self.headers.get("Content-Length", "")
        if not self._body_read and length.isdigit():
            self.rfile.read(min(int(length), MAX_INGEST_BODY))

    def _get_api(self, path: str, query: dict) -> None:
        if path == "/api/status":
            return self._send_json(200, self.app.status())
        if path == "/api/notes":
            return self._send_json(200, self.app.notes())
        if path.startswith("/api/notes/"):
            return self._send_json(200, self.app.note(unquote(path[len("/api/notes/"):])))
        if path == "/api/pending":
            return self._send_json(200, self.app.pending())
        if path == "/api/jobs":
            return self._send_json(200, self.app.list_jobs())
        if path == "/api/audit":
            return self._send_json(200, self.app.audit_events(_limit(query)))
        raise HTTPError(404, "not found")

    def _post_api(self, path: str) -> None:
        routes = {"/api/ask", "/api/decision", "/api/tags", "/api/ingest"}
        if path not in routes:
            raise HTTPError(404, "not found")
        body = self._json_body(MAX_INGEST_BODY if path == "/api/ingest" else MAX_BODY)
        app = self.app
        if path == "/api/ask":
            result = app.ask(_str_field(body, "question", MAX_QUESTION))
        elif path == "/api/decision":
            decision = body.get("decision")
            if decision not in ("yes", "no"):
                raise HTTPError(400, "decision must be yes or no")
            result = app.decide(_str_field(body, "thread_id", 64), decision)
        elif path == "/api/tags":
            note_id = _str_field(body, "note_id", 200)
            tags = _str_list(body, "tags", max_items=MAX_TAGS, max_len=MAX_TAG_LENGTH, min_items=0)
            result = app.propose_tags(note_id, list(dict.fromkeys(tags)))
        else:
            text = body.get("text")
            if not isinstance(text, str):
                raise HTTPError(400, "text must be a string")
            redo = body.get("redo", False)
            if not isinstance(redo, bool):
                raise HTTPError(400, "redo must be true or false")
            mode = body.get("mode")
            if mode is None:
                mode = app.settings.transcript_mode
            elif mode not in TRANSCRIPT_MODES:
                raise HTTPError(400, "mode must be one of: " + ", ".join(TRANSCRIPT_MODES))
            return self._send_json(200, app.submit_ingest(text, redo, mode))
        self._send_json(200, result)

    def _static(self, path: str) -> None:
        rel = unquote(path).lstrip("/") or "index.html"
        if "\x00" in rel:
            raise HTTPError(404, "not found")
        root = STATIC_DIR.resolve()
        target = (root / rel).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise HTTPError(404, "not found")
        ctype = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self._send(200, target.read_bytes(), ctype)

    def _send_json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)


def _limit(query: dict) -> int:
    raw = query.get("limit", ["100"])[0]
    if not raw.isdigit() or not 1 <= int(raw) <= 500:
        raise HTTPError(400, "limit must be a whole number from 1 to 500")
    return int(raw)


def make_server(settings: Settings, *, client=None, ingest_fn=ingest,
                host: str | None = None, port: int = 0) -> ThreadingHTTPServer:
    """Build the server without starting it. Caller runs serve_forever() and, when done, shutdown(),
    server_close() and server.app.close()."""
    server = ThreadingHTTPServer((host or settings.web_host, port), Handler)
    server.app = App(settings, client or make_client(settings), ingest_fn)
    return server
