import json
import os
import time
from pathlib import Path

import pytest

from agent import __main__ as cli
from agent import tools
from agent.config import Settings
from agent.ingest import ingest, validate_url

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
