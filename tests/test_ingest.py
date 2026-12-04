import json
import os
import time
from pathlib import Path

import pytest

from agent import __main__ as cli
from agent import tools
from agent.config import Settings
from agent.ingest import extract_video_links, ingest, saved_video_notes, validate_url, video_key

FIXTURE = [{"id": "note-001", "title": "Seed", "tags": ["seed"], "text": "Seed note.",
            "transcript": ""}]


def make_settings(tmp_path: Path) -> Settings:
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps(FIXTURE), encoding="utf-8")
    data = tmp_path / "data"
    return Settings(model="m", base_url="http://localhost:1234/v1", data_dir=data,
                    fixtures=fixtures, whisper_model="tiny", whisper_dir=data / "models")


def fake_download(url, workdir):
    media = Path(workdir) / "audio.webm"
    media.write_bytes(b"not really audio")
    info = {"title": "A talk", "uploader": "Jane", "description": "Line one.\nMore text."}
    return media, info


def fake_transcribe(path, settings, progress=print):
    assert Path(path).exists()  # the file must still exist when transcription runs
    return "first line\nsecond line"


def saved(settings: Settings) -> list[dict]:
    return json.loads(settings.notes_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=abc123",
    "https://youtube.com/watch?v=abc123",
    "https://m.youtube.com/watch?v=abc123",
    "https://youtu.be/abc123",
    "https://www.instagram.com/reel/XYZ/",
    "https://instagram.com/p/XYZ/",
])
def test_validate_url_accepts_allowed_hosts(url):
    assert validate_url(url) == url


@pytest.mark.parametrize("url", [
    "http://www.youtube.com/watch?v=abc",
    "file:///etc/passwd",
    "ftp://youtube.com/x",
    "https://localhost/video",
    "https://127.0.0.1/video",
    "https://169.254.169.254/latest/meta-data",
    "https://[::1]/video",
    "https://youtube.com.evil.example/watch?v=abc",
    "https://evil-youtube.com/watch?v=abc",
    "https://notyoutube.com/watch?v=abc",
    "https://user@youtube.com/watch?v=abc",
    "https://user:pass@youtube.com/watch?v=abc",
    "https://@youtube.com/watch?v=abc",
    "https://youtube.com:8443/watch?v=abc",
    "https://youtube.com.:443/watch?v=abc",
    "https://youtube.com./watch?v=abc",
    " https://youtu.be/abc",
    "https://youtu.be/abc\n",
    "",
    None,
])
def test_validate_url_rejects_everything_else(url):
    with pytest.raises(ValueError):
        validate_url(url)


def test_ingest_creates_note_with_title_tags_text_and_transcript(tmp_path):
    settings = make_settings(tmp_path)
    note_id = ingest(settings, "https://youtu.be/abc123",
                     download=fake_download, transcribe=fake_transcribe, progress=lambda m: None)
    assert note_id == "note-002"
    note = saved(settings)[1]
    assert note == {
        "id": "note-002",
        "title": "A talk",
        "tags": ["youtube"],
        "text": "Source: https://youtu.be/abc123\nUploader: Jane\n\nLine one.\nMore text.",
        "transcript": "first line\nsecond line",
    }


def test_instagram_video_by_title_uses_first_description_line(tmp_path):
    settings = make_settings(tmp_path)

    def download(url, workdir):
        info = {"title": "Video by someone", "uploader": "someone",
                "description": "\n  \nRecipe for bread  \nmore"}
        return fake_download(url, workdir)[0], info

    ingest(settings, "https://www.instagram.com/reel/XYZ/", download=download,
           transcribe=fake_transcribe, progress=lambda m: None)
    note = saved(settings)[1]
    assert note["title"] == "Recipe for bread"
    assert note["tags"] == ["instagram"]


def test_description_is_capped_at_2000_characters(tmp_path):
    settings = make_settings(tmp_path)

    def download(url, workdir):
        return fake_download(url, workdir)[0], {"title": "T", "description": "x" * 5000}

    ingest(settings, "https://youtu.be/abc", download=download,
           transcribe=fake_transcribe, progress=lambda m: None)
    text = saved(settings)[1]["text"]
    assert text.split("\n\n", 1)[1] == "x" * 2000


def test_reingest_same_url_replaces_content_and_keeps_id_and_tags(tmp_path):
    settings = make_settings(tmp_path)
    url = "https://youtu.be/abc123"
    first = ingest(settings, url, download=fake_download, transcribe=fake_transcribe,
                   progress=lambda m: None)
    tools.update_note_tags(settings.notes_path, first, ["cooking", "bread"])

    second = ingest(settings, url, download=fake_download,
                    transcribe=lambda p, s, progress=print: "new transcript",
                    progress=lambda m: None)

    notes = saved(settings)
    assert second == first
    assert len(notes) == 2
    note = notes[1]
    assert note["transcript"] == "new transcript"
    assert note["tags"] == ["cooking", "bread"]


def test_empty_transcript_is_an_error_and_writes_nothing(tmp_path):
    settings = make_settings(tmp_path)
    before = json.dumps(FIXTURE)
    with pytest.raises(ValueError):
        ingest(settings, "https://youtu.be/abc123", download=fake_download,
               transcribe=lambda p, s, progress=print: "   \n ", progress=lambda m: None)
    assert json.loads(settings.notes_path.read_text(encoding="utf-8")) == json.loads(before)
    assert sorted(p.name for p in settings.data_dir.iterdir()) == ["notes.json"]


def test_disallowed_url_never_downloads(tmp_path):
    settings = make_settings(tmp_path)
    called = []

    def download(url, workdir):
        called.append(url)
        return fake_download(url, workdir)

    with pytest.raises(ValueError):
        ingest(settings, "https://localhost/x", download=download,
               transcribe=fake_transcribe, progress=lambda m: None)
    assert called == []


def test_temp_media_is_removed_after_ingest(tmp_path):
    settings = make_settings(tmp_path)
    seen = {}

    def download(url, workdir):
        seen["dir"] = Path(workdir)
        return fake_download(url, workdir)

    ingest(settings, "https://youtu.be/abc", download=download,
           transcribe=fake_transcribe, progress=lambda m: None)
    assert not seen["dir"].exists()


def test_cli_one_failure_does_not_stop_the_rest(tmp_path, monkeypatch, capsys):
    settings = make_settings(tmp_path)

    def fake_ingest(settings, url, **kwargs):
        if "bad" in url:
            raise RuntimeError("download failed")
        return tools.add_or_replace_note(
            settings.notes_path, source=f"Source: {url}", title="Good video",
            text=f"Source: {url}\nUploader: \n\n", transcript="ok", tags=["youtube"])

    monkeypatch.setattr(cli, "ingest", fake_ingest)
    code = cli.cmd_ingest(settings, ["https://youtu.be/bad", "https://youtu.be/good"])
    out = capsys.readouterr()

    assert code == 1
    assert "note-002  Good video" in out.out
    assert "download failed" in out.err
    log = [json.loads(line) for line in settings.audit_path.read_text(encoding="utf-8").splitlines()]
    assert [entry["event"] for entry in log] == ["error", "ingest"]
    assert log[1]["note_id"] == "note-002"


def test_cli_exit_zero_when_all_succeed(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    monkeypatch.setattr(cli, "ingest", lambda settings, url, **kw: "note-002")
    monkeypatch.setattr(tools, "get_note", lambda path, note_id: "T\nTags: \n\n")
    assert cli.cmd_ingest(settings, ["https://youtu.be/a"]) == 0


def test_lock_released_after_exception(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    settings.notes_path  # create the notes file
    lock = settings.notes_path.with_name("notes.json.lock")

    def boom(src, dst):
        raise OSError("disk gone")

    monkeypatch.setattr(tools.os, "replace", boom)
    with pytest.raises(OSError):
        tools.add_or_replace_note(settings.notes_path, source="Source: x", title="T",
                                  text="Source: x", transcript="t", tags=[])
    assert not lock.exists()


def test_stale_lock_is_ignored(tmp_path):
    settings = make_settings(tmp_path)
    path = settings.notes_path
    lock = path.with_name("notes.json.lock")
    lock.write_text("crashed")
    old = time.time() - 120
    os.utime(lock, (old, old))
    tools.update_note_tags(path, "note-001", ["fixed"])
    assert not lock.exists()
    assert json.loads(path.read_text(encoding="utf-8"))[0]["tags"] == ["fixed"]


def test_fresh_lock_times_out_without_touching_it(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    path = settings.notes_path
    lock = path.with_name("notes.json.lock")
    lock.write_text("someone else")
    monkeypatch.setattr(tools, "LOCK_TIMEOUT", 0.1)
    with pytest.raises(TimeoutError):
        tools.update_note_tags(path, "note-001", ["x"])
    assert lock.read_text() == "someone else"


# ---- pasted text: finding video links -------------------------------------

def test_mixed_chat_text_keeps_only_single_videos():
    text = ("Hey, check this out: https://youtu.be/abc123?si=xyz&utm_source=share.\n"
            "Also (see https://www.instagram.com/reel/CODE1/) and <https://m.youtube.com/watch?v=def456>.\n"
            "Channel https://www.youtube.com/@somechannel and playlist "
            "https://www.youtube.com/playlist?list=PL1 and the site https://example.com/page\n")
    urls, ignored = extract_video_links(text)
    assert urls == ["https://www.youtube.com/watch?v=abc123",
                    "https://www.instagram.com/reel/CODE1/",
                    "https://www.youtube.com/watch?v=def456"]
    assert ignored == 3


def test_markdown_brackets_quotes_and_punctuation_are_handled():
    text = ('[Talk](https://youtu.be/abc123) and **https://www.youtube.com/shorts/sh0rt_1**, '
            '`https://youtu.be/abc123`, "https://youtu.be/def456" (https://youtu.be/ghi789).')
    urls, ignored = extract_video_links(text)
    assert urls == ["https://www.youtube.com/watch?v=abc123",
                    "https://www.youtube.com/watch?v=sh0rt_1",
                    "https://www.youtube.com/watch?v=def456",
                    "https://www.youtube.com/watch?v=ghi789"]
    assert ignored == 0


@pytest.mark.parametrize("text, expected", [
    ("https://www.youtube.com/watch?v=abc123&t=5", "https://www.youtube.com/watch?v=abc123"),
    ("https://youtube.com/watch?v=abc123", "https://www.youtube.com/watch?v=abc123"),
    ("https://m.youtube.com/watch?v=abc123", "https://www.youtube.com/watch?v=abc123"),
    ("http://youtube.com/watch?v=abc123", "https://www.youtube.com/watch?v=abc123"),
    ("youtube.com/watch?v=abc123", "https://www.youtube.com/watch?v=abc123"),
    ("https://youtu.be/abc123", "https://www.youtube.com/watch?v=abc123"),
    ("http://youtu.be/abc123", "https://www.youtube.com/watch?v=abc123"),
    ("youtu.be/abc123", "https://www.youtube.com/watch?v=abc123"),
    ("https://youtube.com/shorts/abc123", "https://www.youtube.com/watch?v=abc123"),
    ("https://www.youtube.com/live/abc123", "https://www.youtube.com/watch?v=abc123"),
    ("https://m.youtube.com/shorts/abc123?feature=share", "https://www.youtube.com/watch?v=abc123"),
    ("https://www.instagram.com/reel/CODE1/", "https://www.instagram.com/reel/CODE1/"),
    ("https://instagram.com/reel/CODE1", "https://www.instagram.com/reel/CODE1/"),
    ("https://www.instagram.com/reels/CODE1/", "https://www.instagram.com/reel/CODE1/"),
    ("https://www.instagram.com/p/CODE1/?igsh=x", "https://www.instagram.com/p/CODE1/"),
    ("https://instagram.com/tv/CODE1/", "https://www.instagram.com/tv/CODE1/"),
    ("https://www.instagram.com/someuser/reel/CODE1/", "https://www.instagram.com/reel/CODE1/"),
])
def test_every_accepted_form_gives_one_canonical_https_url(text, expected):
    urls, ignored = extract_video_links(text)
    assert urls == [expected] and ignored == 0
    assert validate_url(urls[0]) == urls[0]


@pytest.mark.parametrize("text", [
    "https://www.youtube.com/@channel",
    "https://www.youtube.com/channel/UC123",
    "https://www.youtube.com/playlist?list=PL123",
    "https://www.youtube.com/results?search_query=x",
    "https://www.youtube.com/watch",
    "https://youtu.be/",
    "https://www.instagram.com/someuser/",
    "https://www.instagram.com/reel/",
    "https://example.com/watch?v=abc123",
    "https://localhost/video",
    "https://youtube.com.evil.example/watch?v=abc123",
    "https://youtube.com.evil.example/",
    "https://notyoutube.com/watch?v=abc123",
    "evil.example/youtube.com/watch?v=abc123",
    "https://user@youtube.com/watch?v=abc123",
    "https://youtube.com:8443/watch?v=abc123",
    "ftp://youtu.be/abc123",
])
def test_rejected_links_are_counted_as_ignored_and_never_accepted(text):
    assert extract_video_links(text) == ([], 1)


def test_e_mail_address_is_not_a_link():
    assert extract_video_links("write to user@youtube.com") == ([], 0)


def test_lookalike_is_ignored_while_the_real_link_next_to_it_is_kept():
    text = "youtube.com.evil.example/watch?v=abc123 youtube.com/watch?v=abc123"
    assert extract_video_links(text) == (["https://www.youtube.com/watch?v=abc123"], 1)


def test_every_extracted_url_passes_validate_url():
    text = "https://youtu.be/a1 https://www.instagram.com/tv/b2/ https://m.youtube.com/shorts/c3"
    urls, _ = extract_video_links(text)
    assert len(urls) == 3
    for url in urls:
        assert validate_url(url) == url


def test_same_video_is_queued_once_across_forms_and_tracking_parameters():
    text = ("https://youtu.be/abc123 https://www.youtube.com/watch?v=abc123&feature=share "
            "youtube.com/shorts/abc123 https://youtu.be/abc123?si=zzz")
    assert extract_video_links(text) == (["https://www.youtube.com/watch?v=abc123"], 0)
    insta = "instagram.com/p/CODE1 https://www.instagram.com/reel/CODE1/ https://www.instagram.com/p/CODE1/"
    assert extract_video_links(insta) == (["https://www.instagram.com/p/CODE1/"], 0)


def test_first_seen_order_is_kept():
    text = "https://youtu.be/bbb222 https://youtu.be/aaa111 https://youtu.be/bbb222"
    urls, _ = extract_video_links(text)
    assert urls == ["https://www.youtube.com/watch?v=bbb222", "https://www.youtube.com/watch?v=aaa111"]


def test_video_key_is_the_same_for_every_url_form_of_one_video():
    assert video_key("https://youtu.be/abc123") == video_key("https://www.youtube.com/watch?v=abc123")
    assert video_key("https://www.instagram.com/reel/CODE1") == video_key("https://www.instagram.com/reel/CODE1/")
    assert video_key("https://www.youtube.com/@channel") is None
    assert video_key("https://evil.example/watch?v=abc123") is None


def test_redo_of_an_old_youtu_be_note_replaces_it_and_does_not_duplicate(tmp_path):
    settings = make_settings(tmp_path)
    first = ingest(settings, "https://youtu.be/abc123", download=fake_download,
                   transcribe=fake_transcribe, progress=lambda m: None)
    tools.update_note_tags(settings.notes_path, first, ["cooking"])

    again = ingest(settings, "https://www.youtube.com/watch?v=abc123", download=fake_download,
                   transcribe=lambda p, s, progress=print: "new transcript", progress=lambda m: None)

    notes = saved(settings)
    assert again == first and len(notes) == 2
    assert notes[1]["tags"] == ["cooking"] and notes[1]["transcript"] == "new transcript"
    assert notes[1]["text"].startswith("Source: https://www.youtube.com/watch?v=abc123\n")


def test_saved_video_notes_maps_every_saved_form_to_its_note(tmp_path):
    settings = make_settings(tmp_path)
    tools.add_or_replace_note(settings.notes_path, source="Source: https://instagram.com/reel/CODE1",
                              title="Reel", text="Source: https://instagram.com/reel/CODE1\n\nx",
                              transcript="t", tags=["instagram"])
    assert saved_video_notes(settings.notes_path) == {"instagram:CODE1": "note-002"}


def test_glued_links_are_found_and_file_names_are_not_counted():
    from agent.ingest import extract_video_links

    text = "see:https://youtu.be/aaa,https://youtu.be/bbbhttps://youtu.be/ccc edit node.js and agent.py:42"
    urls, ignored = extract_video_links(text)
    assert [u.rsplit("=", 1)[1] for u in urls] == ["aaa", "bbb", "ccc"]
    assert ignored == 0
