import json

import pytest

from agent import tools


def write_notes(tmp_path, notes):
    path = tmp_path / "notes.json"
    path.write_text(json.dumps(notes, ensure_ascii=False), encoding="utf-8")
    return path


def note(id, title, tags=(), text="", transcript=""):
    return {"id": id, "title": title, "tags": list(tags), "text": text, "transcript": transcript}


def test_full_question_ranks_right_note_first(tmp_path):
    path = write_notes(tmp_path, [
        note("n1", "Dough proof times", ["baking", "proof"], "Let it rise in a warm spot."),
        note("n2", "Pasta dough", ["pasta"], "Egg pasta dough rests thirty minutes."),
        note("n3", "Gardening", ["plants"], "Tomatoes need sun."),
    ])
    question = tools.search_notes(path, "How long should the dough proof?")
    assert question[0]["id"] == "n1"
    assert question == tools.search_notes(path, "dough proof")


def test_title_and_tag_hits_outrank_body_hits(tmp_path):
    path = write_notes(tmp_path, [
        note("body", "Random", [], "Bread bread bread."),
        note("tag", "Random two", ["bread"], "Nothing here."),
    ])
    assert [r["id"] for r in tools.search_notes(path, "bread")] == ["tag", "body"]


def test_rare_terms_outrank_common_terms(tmp_path):
    path = write_notes(tmp_path, [
        note("common1", "A", [], "water"),
        note("common2", "B", [], "water"),
        note("common3", "C", [], "water"),
        note("rare", "D", [], "salt"),
    ])
    assert tools.search_notes(path, "water salt")[0]["id"] == "rare"


def test_only_matching_notes_are_returned(tmp_path):
    path = write_notes(tmp_path, [
        note("yes", "Tomatoes", [], "Grow tomatoes in sun."),
        note("no", "Bread", [], "Flour and water."),
    ])
    assert [r["id"] for r in tools.search_notes(path, "tomatoes")] == ["yes"]
    assert tools.search_notes(path, "zzzz") == []
    assert tools.search_notes(path, "the") == []


def test_search_is_case_insensitive_and_searches_transcripts(tmp_path):
    path = write_notes(tmp_path, [note("v", "Talk", [], "", "The Starter needs feeding.")])
    assert tools.search_notes(path, "STARTER") == [{"id": "v", "title": "Talk"}]


def test_search_returns_at_most_ten(tmp_path):
    path = write_notes(tmp_path, [note(f"n{i}", f"Sourdough {i}") for i in range(12)])
    assert len(tools.search_notes(path, "sourdough")) == 10


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_raises(tmp_path, query):
    path = write_notes(tmp_path, [note("n1", "T")])
    with pytest.raises(ValueError):
        tools.search_notes(path, query)


def test_get_note_returns_title_tags_and_text(tmp_path):
    path = write_notes(tmp_path, [note("n1", "Crème brûlée", ["dessert", "eggs"], "Café crème.")])
    assert tools.get_note(path, "n1") == "Crème brûlée\nTags: dessert, eggs\n\nCafé crème."


def test_get_transcript_returns_transcript_or_clear_message(tmp_path):
    path = write_notes(tmp_path, [
        note("v", "Video", [], "", "Full transcript."),
        note("p", "Plain", [], "Just text."),
    ])
    assert tools.get_transcript(path, "v") == "Full transcript."
    assert "no transcript" in tools.get_transcript(path, "p").lower()


@pytest.mark.parametrize("func, args", [
    (tools.get_note, ("missing",)),
    (tools.get_transcript, ("missing",)),
    (tools.update_note_tags, ("missing", ["x"])),
])
def test_unknown_id_raises(tmp_path, func, args):
    path = write_notes(tmp_path, [note("n1", "T")])
    with pytest.raises(ValueError):
        func(path, *args)


def test_wrong_id_type_raises(tmp_path):
    path = write_notes(tmp_path, [note("n1", "T")])
    with pytest.raises(ValueError):
        tools.get_note(path, 1)


def test_update_note_tags_persists_and_changes_only_that_note(tmp_path):
    path = write_notes(tmp_path, [note("n1", "A", ["old"]), note("n2", "B", ["keep"])])
    message = tools.update_note_tags(path, "n1", ["new", "tags"])
    assert "n1" in message
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved[0]["tags"] == ["new", "tags"]
    assert saved[1]["tags"] == ["keep"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.json"]


@pytest.mark.parametrize("tags", ["bread", [1], ["ok", None]])
def test_bad_tags_raise_and_leave_file_unchanged(tmp_path, tags):
    path = write_notes(tmp_path, [note("n1", "A", ["old"])])
    before = path.read_bytes()
    with pytest.raises(ValueError):
        tools.update_note_tags(path, "n1", tags)
    assert path.read_bytes() == before


def test_unknown_id_update_leaves_file_unchanged(tmp_path):
    path = write_notes(tmp_path, [note("n1", "A", ["old"])])
    before = path.read_bytes()
    with pytest.raises(ValueError):
        tools.update_note_tags(path, "nope", ["x"])
    assert path.read_bytes() == before


def test_failed_replace_leaves_file_unchanged_and_no_temp_files(tmp_path, monkeypatch):
    path = write_notes(tmp_path, [note("n1", "A", ["old"])])
    before = path.read_bytes()

    def boom(src, dst):
        raise OSError("disk gone")

    monkeypatch.setattr(tools.os, "replace", boom)
    with pytest.raises(OSError):
        tools.update_note_tags(path, "n1", ["new"])
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.json"]


def test_get_note_ends_with_transcript_hint_only_when_there_is_a_transcript(tmp_path):
    path = write_notes(tmp_path, [
        note("v1", "Video", ["youtube"], "Short description.", transcript="Full talk."),
        note("p1", "Plain", [], "No video here.", transcript=""),
    ])
    with_transcript = tools.get_note(path, "v1")
    assert with_transcript.splitlines()[-1] == tools.TRANSCRIPT_HINT.format(note_id="v1")
    assert "get_transcript" in with_transcript.splitlines()[-1]
    assert "transcript" not in tools.get_note(path, "p1").lower()
