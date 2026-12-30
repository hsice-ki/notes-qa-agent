import json
import re
import sqlite3
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from agent import retrieval
from agent.config import Settings, load_settings
from agent.graph import build_graph

EMAIL = "someone@example.com"
FAKE_KEY = "sk-" + "x" * 24  # built at runtime; matches the OpenAI key pattern
VOCAB = ["quorum", "upgrade", "garden", "tomato", "sun"]


def vector(text: str) -> list[float]:
    """Fake embedding: counts of a few words. Enough for cosine to prefer the right passage."""
    words = re.findall(r"\w+", text.lower())
    return [float(words.count(w)) for w in VOCAB] + [0.01]


class FakeEmbeddings:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.inputs: list[str] = []  # everything sent to the embedding model
        self.models: list[str] = []

    def create(self, *, model, input):
        self.models.append(model)
        self.inputs.extend(input)
        if self.fail:
            raise ConnectionError("no embedding model is loaded")
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=vector(text))
                                     for i, text in enumerate(input)])


def long_transcript() -> str:
    lines = [f"Segment {i} talks about garden tomato planning and sun for bed {i}."
             for i in range(300)]
    lines[150] = "Segment 150: the quorum needs two of three nodes during the upgrade."
    return "\n".join(lines)


def events_of(calls):
    return [event for event, _ in calls]


def logger(calls):
    return lambda event, **data: calls.append((event, data))


def select(transcript, question, *, client, max_chars=3000, model="text-embedding-nomic-embed-text-v1.5",
           log=None):
    return retrieval.select_passages(transcript, question, max_chars=max_chars, client=client,
                                     model=model, log=log or (lambda *a, **k: None))


def test_long_transcript_returns_relevant_passage_within_limit_with_embeddings():
    embeddings = FakeEmbeddings()
    client = SimpleNamespace(embeddings=embeddings)
    transcript = long_transcript()
    total = len(retrieval.chunk_text(transcript))

    result = select(transcript, "Why does the quorum matter?", client=client)

    assert len(result) <= 3000
    assert result.split("\n", 1)[0] == retrieval.HEADER
    assert "quorum needs two of three" in result
    labels = [int(m) for m in re.findall(r"\[passage (\d+) of \d+\]", result)]
    assert labels == sorted(labels)  # original order
    assert set(re.findall(r"of (\d+)\]", result)) == {str(total)}
    # nomic prefixes are used for the question and the chunks
    assert embeddings.inputs[0].startswith("search_query: Why does the quorum")
    assert all(text.startswith("search_document: ") for text in embeddings.inputs[1:])


def test_long_transcript_still_finds_passage_when_embeddings_fail_and_audits_error():
    client = SimpleNamespace(embeddings=FakeEmbeddings(fail=True))
    calls = []
    result = select(long_transcript(), "quorum upgrade", client=client, log=logger(calls))

    assert len(result) <= 3000
    assert "quorum needs two of three" in result
    assert events_of(calls) == ["error"]
    assert "ConnectionError" in calls[0][1]["message"]


def test_client_without_embeddings_falls_back_to_keywords_and_audits_error():
    calls = []
    result = select(long_transcript(), "quorum upgrade", client=object(), log=logger(calls))

    assert "quorum needs two of three" in result
    assert events_of(calls) == ["error"]


def test_short_transcript_is_returned_unchanged_without_embedding_calls():
    embeddings = FakeEmbeddings()
    short = "Short talk.\nOne line about quorum."
    assert select(short, "quorum?", client=SimpleNamespace(embeddings=embeddings),
                  max_chars=3000) == short
    assert embeddings.inputs == []


def test_email_and_key_in_long_transcript_never_reach_embedding_model():
    embeddings = FakeEmbeddings()
    transcript = long_transcript().replace(
        "Segment 10 ", f"Segment 10 contact {EMAIL} key {FAKE_KEY} ", 1)
    select(transcript, f"Ask {EMAIL} about the quorum", client=SimpleNamespace(embeddings=embeddings))

    sent = "\n".join(embeddings.inputs)
    assert EMAIL not in sent
    assert FAKE_KEY not in sent
    assert "[EMAIL]" in sent and "[API_KEY]" in sent


def test_chunks_are_about_1200_characters_and_cut_on_lines():
    text = "\n".join(f"line {i:04d} " + "word " * 40 for i in range(200))
    chunks = retrieval.chunk_text(text)
    assert len(chunks) > 1
    assert all(len(chunk) <= retrieval.CHUNK_CHARS for chunk in chunks)
    for chunk in chunks:
        assert all(line.startswith("line") for line in chunk.split("\n"))  # never cut mid-line


def test_very_long_single_line_is_split_by_force():
    chunks = retrieval.chunk_text("x" * 3000)
    assert all(len(chunk) <= retrieval.CHUNK_CHARS for chunk in chunks)
    assert len(chunks) >= 3


def test_load_settings_defaults_and_minimum(monkeypatch):
    monkeypatch.delenv("TRANSCRIPT_MAX_CHARS", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    settings = load_settings()
    assert settings.transcript_max_chars == 24000
    assert settings.embedding_model == "text-embedding-nomic-embed-text-v1.5"

    monkeypatch.setenv("TRANSCRIPT_MAX_CHARS", "1200")
    with pytest.raises(ValueError, match="at least 1500"):
        load_settings()
    monkeypatch.setenv("TRANSCRIPT_MAX_CHARS", "5000")
    monkeypatch.setenv("EMBEDDING_MODEL", "my-embed")
    settings = load_settings()
    assert settings.transcript_max_chars == 5000
    assert settings.embedding_model == "my-embed"


# Graph level: the model asks for a long transcript; the model and the embedding model see no email.

NOTES = [
    {"id": "note-010", "title": "Cluster call", "tags": ["homelab"],
     "text": "Source: https://youtu.be/abc\n\nCall about the cluster.",
     "transcript": long_transcript().replace("Segment 20 ", f"Segment 20 mail {EMAIL} ", 1)},
]


class FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []

    def create(self, **kwargs):
        self.sent.append(json.loads(json.dumps(kwargs["messages"])))
        return self.replies.pop(0)


def test_graph_get_transcript_returns_passages_and_hides_email(tmp_path):
    embeddings = FakeEmbeddings()
    completions = FakeCompletions([
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(id="c1", function=SimpleNamespace(
                name="get_transcript", arguments=json.dumps({"note_id": "note-010"})))]))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content="The quorum needs two of three nodes [note-010].", tool_calls=None))]),
    ])
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions), embeddings=embeddings)
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps(NOTES), encoding="utf-8")
    settings = Settings(model="m", base_url="http://localhost:1234/v1", data_dir=tmp_path / "data",
                        fixtures=fixtures, transcript_max_chars=3000)
    settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.checkpoint_path, check_same_thread=False)
    graph = build_graph(settings, client, SqliteSaver(conn))
    result = graph.invoke({"question": f"Ask {EMAIL} about the quorum"},
                          {"configurable": {"thread_id": "t"}})
    conn.close()

    tool_message = next(m for m in completions.sent[1] if m["role"] == "tool")
    assert len(tool_message["content"]) <= 3000
    assert "quorum needs two of three" in tool_message["content"]
    assert result["sources"] == ["note-010"]
    assert EMAIL not in json.dumps(completions.sent)
    assert EMAIL not in "\n".join(embeddings.inputs)
    assert EMAIL not in settings.audit_path.read_text(encoding="utf-8")


# --- finding notes by meaning ----------------------------------------------------

def small_note(note_id, title, text):
    return {"id": note_id, "title": title, "tags": [], "text": text, "transcript": ""}


SMALL_NOTES = [small_note("n1", "Cluster", f"upgrade quorum, ask {EMAIL}"), small_note("n2", "Vegetables", "tomato garden"),
               small_note("n3", "Beach", "sun")]


def find(tmp_path, query, embeddings, *, notes=SMALL_NOTES, model="nomic", log=None):
    path = tmp_path / "notes.json"
    path.write_text(json.dumps(notes), encoding="utf-8")
    hits = retrieval.find_notes(path, query, vectors_path=tmp_path / "vectors.json",
                                client=SimpleNamespace(embeddings=embeddings), model=model,
                                log=log or (lambda *a, **k: None))
    return [hit["id"] for hit in hits]


def test_a_note_with_no_shared_keyword_is_found_by_meaning(tmp_path):
    embeddings = FakeEmbeddings()
    embeddings.create = lambda *, model, input: SimpleNamespace(data=[
        SimpleNamespace(index=i, embedding=vector(t.replace("allotment", "tomato")))
        for i, t in enumerate(input)])
    assert find(tmp_path, "allotment", embeddings)[0] == "n2"
    assert find(tmp_path, "allotment", FakeEmbeddings(fail=True)) == []


def test_keyword_and_meaning_rankings_are_merged(tmp_path):
    hits = find(tmp_path, "sun", FakeEmbeddings())
    assert hits[0] == "n3" and len(hits) == len(set(hits)) == 3


def test_search_falls_back_to_keywords_and_audits_error(tmp_path):
    calls = []
    assert find(tmp_path, "tomato", FakeEmbeddings(fail=True), log=logger(calls)) == ["n2"]
    assert events_of(calls) == ["error"]
    assert not (tmp_path / "vectors.json").exists()


def test_only_new_or_changed_notes_are_embedded_again(tmp_path):
    embeddings = FakeEmbeddings()

    def sent(**kwargs):
        embeddings.inputs.clear()
        find(tmp_path, "sun", embeddings, **kwargs)
        return len(embeddings.inputs) - 1  # the query is always sent

    assert sent() == 3
    assert sent() == 0
    changed = [*SMALL_NOTES[:2], small_note("n3", "Beach", "sun and tomato")]
    assert sent(notes=changed) == 1
    assert len(json.loads((tmp_path / "vectors.json").read_text(encoding="utf-8"))) == 3
    assert sent(notes=changed, model="other") == 3
    (tmp_path / "vectors.json").write_text("{broken", encoding="utf-8")
    assert sent(notes=changed) == 3


def test_note_search_never_sends_an_email_to_the_embedding_model(tmp_path):
    embeddings = FakeEmbeddings()
    find(tmp_path, f"quorum {EMAIL}", embeddings)
    assert EMAIL not in "\n".join(embeddings.inputs)
    assert EMAIL not in (tmp_path / "vectors.json").read_text(encoding="utf-8")
