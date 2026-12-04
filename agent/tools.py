"""Note tools over the notes JSON file. Standard library only, UTF-8."""

import json
import math
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

STOPWORDS = frozenset(
    """a about an and are as at be been but by can could did do does for from how i if in
    is it its me my of on or our should so that the these this those to was we were what
    when where which who why will with would you your""".split()
)
MAX_RESULTS = 10
ORIGINAL_KEYS = ("transcript_captions", "transcript_whisper")  # combined mode: the two sources as saved
HEAD_WEIGHT = 3  # title and tag hits
BODY_WEIGHT = 1  # text and transcript hits


def _load(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _words(value: str) -> set[str]:
    return set(re.findall(r"\w+", value.lower()))


def _check_id(note_id) -> None:
    if not isinstance(note_id, str):
        raise ValueError("note_id must be a string")


def _find(notes: list[dict], note_id: str) -> dict:
    for note in notes:
        if note["id"] == note_id:
            return note
    raise ValueError(f"Unknown note id: {note_id}")


def search_notes(path: Path, query: str) -> list[dict]:
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    words = _words(query)
    if not words:
        raise ValueError("query is empty")
    terms = words - STOPWORDS
    if not terms:
        return []

    indexed = []
    for note in _load(path):
        head = _words(note["title"]) | {w for tag in note["tags"] for w in _words(tag)}
        body = _words(note["text"]) | _words(note["transcript"])
        indexed.append((note, head, body))

    # Rare terms count more: idf = log(1 + N / df), df = notes containing the term.
    total = len(indexed)
    df = {t: sum(t in head or t in body for _, head, body in indexed) for t in terms}

    ranked = []
    for index, (note, head, body) in enumerate(indexed):
        score = 0.0
        for t in terms:
            weight = (HEAD_WEIGHT if t in head else 0) + (BODY_WEIGHT if t in body else 0)
            if weight:
                score += weight * math.log(1 + total / df[t])
        if score > 0:
            ranked.append((-score, index, note))

    ranked.sort(key=lambda row: row[:2])
    return [{"id": note["id"], "title": note["title"]} for _, _, note in ranked[:MAX_RESULTS]]


TRANSCRIPT_HINT = (
    'This note has a transcript. Call get_transcript with note_id "{note_id}" '
    "before you say the notes do not answer the question."
)


def get_note(path: Path, note_id: str) -> str:
    _check_id(note_id)
    note = _find(_load(path), note_id)
    body = f"{note['title']}\nTags: {', '.join(note['tags'])}\n\n{note['text']}"
    if note["transcript"].strip():
        body += "\n\n" + TRANSCRIPT_HINT.format(note_id=note_id)
    return body


def get_transcript(path: Path, note_id: str) -> str:
    _check_id(note_id)
    note = _find(_load(path), note_id)
    return note["transcript"] or f"Note {note_id} has no transcript."


LOCK_TIMEOUT = 10.0  # seconds to wait for another process to finish a write
LOCK_STALE = 60.0  # a lock file older than this is left by a crash and is removed


@contextmanager
def _locked(path: Path):
    """Cross-process lock for a read-modify-write of the notes file. Standard library only."""
    lock = path.with_name(path.name + ".lock")
    deadline = time.monotonic() + LOCK_TIMEOUT
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE:
                    lock.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"notes file is locked by another process: {lock}") from None
            time.sleep(0.05)
    os.close(fd)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def update_note_tags(path: Path, note_id: str, tags: list[str]) -> str:
    _check_id(note_id)
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError("tags must be a list of strings")
    path = Path(path)
    with _locked(path):
        notes = _load(path)
        _find(notes, note_id)["tags"] = list(tags)
        _write_atomic(path, notes)
    return f"Updated tags on {note_id}: {', '.join(tags) or '(none)'}"


def add_or_replace_note(path: Path, *, source: str, title: str, text: str,
                        transcript: str, tags: list[str], is_same=None, originals=None) -> str:
    """Add a note, or replace the one whose first text line equals `source`.

    `is_same(first_line)` replaces that test when given. A replaced note keeps its id and tags.
    `originals` holds the source transcripts of a combined note. A replaced note loses any original
    it does not get again, so a note re-ingested in another mode has no stale originals.
    Returns the note id.
    """
    path = Path(path)
    same = is_same or (lambda first: first == source)
    with _locked(path):
        notes = _load(path)
        existing = next(
            (n for n in notes if same(str(n.get("text", "")).split("\n", 1)[0])), None
        )
        if existing is not None:
            for key in ORIGINAL_KEYS:
                existing.pop(key, None)
            existing.update(title=title, text=text, transcript=transcript, **(originals or {}))
            note_id = existing["id"]
        else:
            note_id = _next_id(notes)
            notes.append({"id": note_id, "title": title, "tags": list(tags),
                          "text": text, "transcript": transcript, **(originals or {})})
        _write_atomic(path, notes)
    return note_id


def _next_id(notes: list[dict]) -> str:
    numbers = [int(m.group(1)) for n in notes
               if (m := re.fullmatch(r"note-(\d+)", str(n.get("id", ""))))]
    return f"note-{max(numbers, default=0) + 1:03d}"


def _write_atomic(path: Path, notes: list[dict]) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(notes, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
