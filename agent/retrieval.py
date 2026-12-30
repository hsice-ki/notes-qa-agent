"""Find notes by keyword and meaning, and pick the passages of a long transcript that answer
the question. Standard library only.

Short transcripts come back unchanged. A long one is redacted as a whole, cut into chunks on
line boundaries, scored (embedding similarity plus keyword overlap), and the best chunks that
fit the limit are returned in their original order. Redaction runs before chunking, so a secret
cannot be split across chunks and slip past it.
"""

import hashlib
import json
import math
import re
from pathlib import Path

from agent.redact import redact
from agent.tools import MAX_RESULTS, STOPWORDS, _load, _write_atomic, search_notes

CHUNK_CHARS = 1200
OVERLAP_CHARS = 200
KEYWORD_WEIGHT = 0.5  # added to the embedding cosine; keyword overlap is 0 to 1
EMBED_BATCH = 64
NOTE_CHARS = 4000  # start of a note that is embedded; nomic-embed reads 2048 tokens
RRF_K = 60  # usual constant for reciprocal rank fusion
HEADER = ("These are excerpts from a long transcript: the passages most relevant to the "
          "question, in their original order.")


def find_notes(path: Path, query: str, *, vectors_path: Path, client, model: str, log) -> list[dict]:
    """search_notes merged with a ranking by meaning. Keywords only if embedding fails."""
    by_keyword = search_notes(path, query)
    try:
        by_meaning = _notes_by_meaning(_load(path), redact(query), vectors_path, client, model)
    except Exception as exc:  # no embedding model is not a reason to fail the run
        log("error", message=f"embedding failed, using keyword search only: {type(exc).__name__}")
        return by_keyword
    scores, hits = {}, {}
    for ranking in (by_meaning, by_keyword):
        for place, hit in enumerate(ranking):
            scores[hit["id"]] = scores.get(hit["id"], 0) + 1 / (RRF_K + place)
            hits[hit["id"]] = hit
    return [hits[i] for i in sorted(scores, key=scores.get, reverse=True)[:MAX_RESULTS]]


def _notes_by_meaning(notes, query, vectors_path, client, model) -> list[dict]:
    texts = [redact(f"{n['title']}\nTags: {', '.join(n['tags'])}\n{n['text']}")[:NOTE_CHARS]
             for n in notes]
    # The key covers the model and the text, so an edited note or a new model is embedded again.
    keys = [hashlib.sha256(f"{model}\n{text}".encode()).hexdigest() for text in texts]
    try:
        cached = json.loads(vectors_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # missing or damaged: build it again
        cached = {}
    missing = {key: text for key, text in zip(keys, texts) if key not in cached}
    question, *new = _embed(client, model, query, list(missing.values()))
    vectors = cached | dict(zip(missing, new))
    if missing:
        _write_atomic(vectors_path, {key: vectors[key] for key in keys}, indent=None)
    similarity = [_cosine(question, vectors[key]) for key in keys]
    order = sorted(range(len(notes)), key=lambda i: -similarity[i])[:MAX_RESULTS]
    return [{"id": notes[i]["id"], "title": notes[i]["title"]} for i in order]


def select_passages(transcript: str, question: str, *, max_chars: int, client, model: str,
                    log) -> str:
    if len(transcript) <= max_chars:
        return transcript
    text = redact(transcript)
    if len(text) <= max_chars:
        return text
    question = redact(question)
    chunks = chunk_text(text)
    scores = _scores(chunks, question, client, model, log)
    return _assemble(chunks, scores, max_chars)


def chunk_text(text: str) -> list[str]:
    """Chunks of about CHUNK_CHARS, cut between lines. Each chunk repeats up to OVERLAP_CHARS of the last one."""
    pieces = []
    for line in text.splitlines():
        if not line.strip():
            continue
        while len(line) > CHUNK_CHARS:  # one very long line is cut by force
            pieces.append(line[:CHUNK_CHARS])
            line = line[CHUNK_CHARS:]
        pieces.append(line)
    chunks, current = [], []
    for piece in pieces:
        if current and _size(current + [piece]) > CHUNK_CHARS:
            chunks.append("\n".join(current))
            current = _tail(current)
            if _size(current + [piece]) > CHUNK_CHARS:
                current = []
        current.append(piece)
    if current:
        chunks.append("\n".join(current))
    return chunks


def _size(lines: list[str]) -> int:
    return sum(len(line) for line in lines) + len(lines) - 1


def _tail(lines: list[str]) -> list[str]:
    kept: list[str] = []
    for line in reversed(lines):
        if _size([line] + kept) > OVERLAP_CHARS:
            break
        kept.insert(0, line)
    return kept


def _scores(chunks, question, client, model, log) -> list[float]:
    terms = _terms(question)
    keyword = [_overlap(chunk, terms) for chunk in chunks]
    try:
        vectors = _embed(client, model, question, chunks)
    except Exception as exc:  # no embedding model is not a reason to fail the run
        log("error", message=f"embedding failed, using keyword scores only: {type(exc).__name__}")
        return keyword
    query, documents = vectors[0], vectors[1:]
    return [_cosine(query, doc) + KEYWORD_WEIGHT * k for doc, k in zip(documents, keyword)]


def _embed(client, model: str, question: str, chunks: list[str]) -> list[list[float]]:
    if not hasattr(client, "embeddings"):
        raise AttributeError("embeddings")
    # nomic-embed models expect task prefixes; other models get the plain text.
    if "nomic" in model.lower():
        query_text, doc_prefix = "search_query: " + question, "search_document: "
    else:
        query_text, doc_prefix = question, ""
    inputs = [query_text] + [doc_prefix + chunk for chunk in chunks]
    vectors = []
    for start in range(0, len(inputs), EMBED_BATCH):
        response = client.embeddings.create(model=model, input=inputs[start:start + EMBED_BATCH])
        vectors.extend(list(item.embedding) for item in sorted(response.data, key=lambda d: d.index))
    if len(vectors) != len(inputs):
        raise ValueError("embedding count does not match the input")
    return vectors


def _terms(question: str) -> set[str]:
    return {w for w in re.findall(r"\w+", question.lower()) if w not in STOPWORDS}


def _overlap(chunk: str, terms: set[str]) -> float:
    if not terms:
        return 0.0
    return len(terms & set(re.findall(r"\w+", chunk.lower()))) / len(terms)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _assemble(chunks: list[str], scores: list[float], max_chars: int) -> str:
    total = len(chunks)
    budget = max_chars - len(HEADER) - 2  # 2 for the blank line after the header
    chosen, used = [], 0
    for i in sorted(range(total), key=lambda i: (-scores[i], i)):
        block = f"[passage {i + 1} of {total}]\n{chunks[i]}"
        cost = len(block) + (2 if chosen else 0)  # 2 for the blank line between passages
        if used + cost <= budget:
            chosen.append((i, block))
            used += cost
    chosen.sort()
    return HEADER + "\n\n" + "\n\n".join(block for _, block in chosen)
