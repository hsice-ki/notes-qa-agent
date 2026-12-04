"""Command line: python -m agent ask "question" | resume <thread_id> | ingest [--mode captions|whisper] <url> [<url> ...] | web [--port N] | sync-notion"""

import argparse
import sqlite3
import sys
import uuid

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from openai import OpenAI

from agent import audit, tools
from agent.config import TRANSCRIPT_MODES, Settings, load_settings
from agent.graph import build_graph, start_input
from agent.ingest import ingest, saved_transcript_label


class Paused(Exception):
    """The owner did not answer the approval prompt; nothing was written."""


def make_client(settings: Settings) -> OpenAI:
    return OpenAI(base_url=settings.base_url, api_key="lm-studio", timeout=300, max_retries=0)


def open_checkpointer(settings: Settings):
    path = settings.checkpoint_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    return conn, SqliteSaver(conn)


def ask_decision(payload: dict) -> str:
    print("Proposed change:")
    print(f"  note:     {payload.get('note_id')}")
    print(f"  tags now: {', '.join(payload.get('current_tags', [])) or '(none)'}")
    print(f"  tags new: {', '.join(payload.get('new_tags', [])) or '(none)'}")
    while True:
        try:
            line = input("Approve? [yes/no] ")
        except (EOFError, KeyboardInterrupt):
            raise Paused from None
        if line in ("yes", "no"):
            return line


def drive(graph, config: dict, thread_id: str, value, payload: dict | None = None) -> int:
    try:
        if payload is not None:
            value = Command(resume=ask_decision(payload))
        while True:
            result = graph.invoke(value, config)
            interrupts = result.get("__interrupt__")
            if not interrupts:
                break
            value = Command(resume=ask_decision(interrupts[0].value))
    except Paused:
        print(f"\nNo change written. Resume with: python -m agent resume {thread_id}")
        return 0

    if result["error"]:
        print(f"Error: {result['error']}", file=sys.stderr)
        return 1
    print(result["answer"])
    print("Sources: " + (", ".join(result["sources"]) or "none"))
    return 0


def cmd_ask(settings: Settings, question: str) -> int:
    thread_id = str(uuid.uuid4())
    print(f"Thread: {thread_id}")
    config = {"configurable": {"thread_id": thread_id}}
    conn, saver = open_checkpointer(settings)
    try:
        graph = build_graph(settings, make_client(settings), saver)
        return drive(graph, config, thread_id, start_input(question))
    finally:
        conn.close()


def cmd_resume(settings: Settings, thread_id: str) -> int:
    config = {"configurable": {"thread_id": thread_id}}
    conn, saver = open_checkpointer(settings)
    try:
        graph = build_graph(settings, make_client(settings), saver)
        snapshot = graph.get_state(config)
        if not snapshot.values or not snapshot.next:
            print(f"Thread {thread_id} is unknown or already finished.", file=sys.stderr)
            return 1
        interrupts = [i for task in snapshot.tasks for i in task.interrupts]
        if not interrupts:
            print(f"Thread {thread_id} is not waiting for approval.", file=sys.stderr)
            return 1
        return drive(graph, config, thread_id, None, payload=interrupts[0].value)
    finally:
        conn.close()


def cmd_ingest(settings: Settings, urls: list[str], mode: str | None = None) -> int:
    failed = 0
    for url in urls:
        try:
            note_id = ingest(settings, url, mode=mode)
            title = tools.get_note(settings.notes_path, note_id).split("\n", 1)[0]
            audit.log(settings.audit_path, "ingest", url=url, note_id=note_id)
            print(f"{note_id}  {title}")
            print(f"  transcript: {saved_transcript_label(settings.notes_path, note_id)}")
        except Exception as exc:  # one bad link must not stop the rest
            failed += 1
            audit.log(settings.audit_path, "error", url=url, message=str(exc))
            print(f"error: {url}: {exc}", file=sys.stderr)
    return 1 if failed else 0


def cmd_web(settings: Settings, port: int) -> int:
    from agent.web import make_server  # imported here: web.py imports this module

    server = make_server(settings, port=port)
    print(f"Serving on http://{settings.web_host}:{server.server_address[1]}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    finally:
        server.server_close()
        server.app.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m agent")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="ask a question about the notes")
    ask.add_argument("question")
    resume = sub.add_parser("resume", help="answer a paused approval")
    resume.add_argument("thread_id")
    add = sub.add_parser("ingest", help="save YouTube or Instagram videos as notes")
    add.add_argument("--mode", choices=TRANSCRIPT_MODES, default=None,
                     help="captions (default: YouTube captions, Whisper if none), whisper, or "
                          "combined (experimental: captions and Whisper merged by the local model)")
    add.add_argument("urls", nargs="+", metavar="url")
    web = sub.add_parser("web", help="serve the web UI on localhost")
    web.add_argument("--port", type=int, default=8000)
    sub.add_parser("sync-notion", help="read the Notion inbox into notes (read only)")
    args = parser.parse_args(argv)

    settings = load_settings()
    try:
        if args.command == "ask":
            return cmd_ask(settings, args.question)
        if args.command == "ingest":
            return cmd_ingest(settings, args.urls, args.mode)
        if args.command == "web":
            return cmd_web(settings, args.port)
        if args.command == "sync-notion":
            from agent.notion import cmd_sync_notion  # imported here to keep startup light

            return cmd_sync_notion(settings)
        return cmd_resume(settings, args.thread_id)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
