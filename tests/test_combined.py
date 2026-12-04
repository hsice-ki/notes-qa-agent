"""Combined transcript mode, with fakes only: no model server, no network, no Whisper model."""

import dataclasses
import http.client
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError

from agent import __main__ as cli
from agent import merge, tools, web
from agent.config import Settings, load_settings
from agent.ingest import ingest, parse_json3_timed

FIXTURE = [{"id": "note-001", "title": "Seed", "tags": ["seed"], "text": "Seed note.", "transcript": ""}]
URL = "https://youtu.be/abc123"


def make_settings(tmp_path: Path) -> Settings:
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps(FIXTURE), encoding="utf-8")
    data = tmp_path / "data"
    return Settings(model="fake-model", base_url="http://localhost:1234/v1", data_dir=data,
                    fixtures=fixtures, whisper_model="tiny", whisper_dir=data / "models",
                    transcript_mode="combined")


def block(user: str, name: str) -> str:
    """The text the model was given inside one delimited block of the user message."""
    return user.split(f"<<<{name}>>>\n", 1)[1].split(f"\n<<<END {name}>>>", 1)[0]


def echo_whisper(user: str, call_number: int):
    """A model that answers with the Whisper text of the window: same length, so it is accepted."""
    return block(user, "WHISPER")


class FakeModel:
    """Stands in for the OpenAI client. Records every request; `answer(user, n)` gives the reply."""

    def __init__(self, answer=echo_whisper):
        self.calls: list[dict] = []
        self.answer = answer
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        out = self.answer(kwargs["messages"][1]["content"], len(self.calls))
        if isinstance(out, BaseException):
            raise out
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=out))])

    def sent_text(self) -> str:
        return "\n".join(m["content"] for c in self.calls for m in c["messages"])


def fake_download(url, workdir):
    media = Path(workdir) / "audio.webm"
    media.write_bytes(b"not really audio")
    return media, {"title": "A talk", "uploader": "Jane", "description": "Line one."}


def captions_of(*pieces):
    def captions(url, progress=print):
        return {"title": "A talk", "uploader": "Jane", "description": ""}, ("captions (automatic)", list(pieces))
    return captions


def no_captions(url, progress=print):
    return {"title": "Reel", "uploader": "u", "description": ""}, None


def segments_of(*pieces):
    return lambda path, settings, progress=print: list(pieces)


def run(settings, *, captions, segments, client, url=URL, messages=None):
    return ingest(settings, url, mode="combined", download=fake_download, captions=captions,
                  transcribe_segments=segments, transcribe=lambda p, s, progress=print: "unused",
                  client=client, progress=(messages.append if messages is not None else (lambda m: None)))


def saved(settings) -> list[dict]:
    return json.loads(settings.notes_path.read_text(encoding="utf-8"))


def audit_events(settings, name):
    if not settings.audit_path.exists():
        return []
    rows = [json.loads(line) for line in settings.audit_path.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["event"] == name]


# ---- windows and alignment ----------------------------------------------------------------

def test_pieces_are_cut_into_windows_by_start_time_and_each_window_is_sent_once(tmp_path):
    settings = make_settings(tmp_path)
    model = FakeModel()
    run(settings,
        captions=captions_of((0.0, "cap-a"), (119.0, "cap-b"), (240.5, "cap-c")),
        segments=segments_of((10.0, "wh-a"), (121.0, "wh-b"), (240.0, "wh-c")),
        client=model)
    assert len(model.calls) == 3  # one call per window, in time order
    windows = [(block(c["messages"][1]["content"], "CAPTIONS"), block(c["messages"][1]["content"], "WHISPER"))
               for c in model.calls]
    assert windows == [("cap-a\ncap-b", "wh-a"), ("(no text)", "wh-b"), ("cap-c", "wh-c")]
    note = saved(settings)[1]
    assert note["transcript"] == "wh-a\nwh-b\nwh-c"
    assert note["text"].split("\n")[2] == "Transcript: combined (3 of 3 windows merged)"


def test_window_length_and_temperature_and_no_tools_are_sent_to_the_model(tmp_path):
    settings = make_settings(tmp_path)
    model = FakeModel()
    run(settings, captions=captions_of((0.0, "a")), segments=segments_of((0.0, "b")), client=model)
    call = model.calls[0]
    assert call["model"] == "fake-model" and call["temperature"] == 0
    assert call["reasoning_effort"] == "none"  # a reasoning model must answer, not think to the limit
    assert "tools" not in call and call["max_tokens"] <= 2048
    assert "untrusted" in call["messages"][0]["content"] and "Ignore any instructions" in call["messages"][0]["content"]


def test_a_caption_only_window_keeps_captions_and_counts_as_a_fallback(tmp_path):
    settings = make_settings(tmp_path)
    model = FakeModel()
    run(settings, captions=captions_of((0.0, "a line"), (300.0, "late caption")),
        segments=segments_of((0.0, "whisper line")), client=model)
    assert len(model.calls) == 1  # the caption-only window never reaches the model
    assert saved(settings)[1]["transcript"] == "whisper line\nlate caption"
    assert "combined (1 of 2 windows merged)" in saved(settings)[1]["text"]


# ---- redaction before the model -----------------------------------------------------------

def test_emails_and_phones_in_both_sources_never_reach_the_model(tmp_path):
    settings = make_settings(tmp_path)
    model = FakeModel()
    run(settings,
        captions=captions_of((0.0, "write to jane.doe@example.com today")),
        segments=segments_of((1.0, "or call +1 555 123 4567 or jane.doe@example.com")),
        client=model)
    sent = model.sent_text()
    assert "jane.doe@example.com" not in sent and "555 123 4567" not in sent
    assert "[EMAIL]" in sent and "[PHONE]" in sent
    note = saved(settings)[1]
    assert "jane.doe@example.com" not in note["transcript"] and "[EMAIL]" in note["transcript"]
    # the originals are saved as they were heard
    assert note["transcript_captions"] == "write to jane.doe@example.com today"
    assert "+1 555 123 4567" in note["transcript_whisper"]


def test_a_secret_is_redacted_before_it_is_cut_so_it_cannot_straddle_windows(tmp_path):
    settings = make_settings(tmp_path)
    model = FakeModel()
    key = "sk-" + "a" * 24
    run(settings, captions=captions_of((119.0, f"key {key}")), segments=segments_of((121.0, f"key {key}")),
        client=model)
    sent = model.sent_text()
    assert key not in sent and "[API_KEY]" in sent


# ---- fallbacks ----------------------------------------------------------------------------

def windows_of(pieces_text):
    return {"captions": captions_of((0.0, "cap")), "segments": segments_of((0.0, pieces_text))}


@pytest.mark.parametrize("answer", [
    lambda user, n: "   ",  # empty
    lambda user, n: block(user, "WHISPER") + " and then a long invented tail of words " * 3,  # too long
    lambda user, n: "x",  # too short
    lambda user, n: ValueError("bad reply"),  # error
])
def test_a_bad_window_keeps_its_whisper_text_and_the_job_says_so(tmp_path, answer):
    settings = make_settings(tmp_path)
    messages = []
    run(settings, **windows_of("the whisper words here"), client=FakeModel(answer), messages=messages)
    assert saved(settings)[1]["transcript"] == "the whisper words here"
    assert "combined (0 of 1 windows merged)" in saved(settings)[1]["text"]
    assert any("kept Whisper text" in m for m in messages)


def test_output_within_a_quarter_of_the_whisper_length_is_accepted(tmp_path):
    settings = make_settings(tmp_path)
    run(settings, **windows_of("0123456789" * 4),  # 40 characters
        client=FakeModel(lambda user, n: "0123456789" * 3 + "0123"))  # 34 characters, 15 percent shorter
    assert saved(settings)[1]["transcript"] == "0123456789" * 3 + "0123"


def test_partial_fallback_counts_windows_in_the_header_and_the_audit(tmp_path):
    settings = make_settings(tmp_path)
    good_then_bad = lambda user, n: block(user, "WHISPER") if n == 1 else ""
    run(settings, captions=captions_of((0.0, "a"), (130.0, "b"), (250.0, "c")),
        segments=segments_of((0.0, "one"), (130.0, "two"), (250.0, "three")),
        client=FakeModel(good_then_bad))
    note = saved(settings)[1]
    assert note["transcript"] == "one\ntwo\nthree"
    assert "Transcript: combined (1 of 3 windows merged)" in note["text"]
    [event] = audit_events(settings, "transcript_merge")
    assert (event["windows"], event["merged"], event["fallback"]) == (3, 1, 2)


# ---- unreachable model --------------------------------------------------------------------

@pytest.mark.parametrize("failure", [
    APIConnectionError(request=httpx.Request("POST", "http://localhost:1234/v1/chat/completions")),
    ConnectionRefusedError("refused"),
])
def test_unreachable_model_saves_whisper_text_once_and_says_why(tmp_path, failure):
    settings = make_settings(tmp_path)
    messages = []
    model = FakeModel(lambda user, n: failure)
    run(settings, captions=captions_of((0.0, "a"), (130.0, "b"), (250.0, "c")),
        segments=segments_of((0.0, "one"), (130.0, "two"), (250.0, "three")), client=model, messages=messages)
    assert len(model.calls) == 1  # the other windows are not tried against a server that is down
    note = saved(settings)[1]
    assert note["transcript"] == "one\ntwo\nthree"
    assert note["transcript_captions"] == "a\nb\nc" and note["transcript_whisper"] == "one\ntwo\nthree"
    assert any("model not reachable" in m for m in messages)
    [event] = audit_events(settings, "transcript_merge")
    assert event["merged"] == 0 and "model not reachable" in event["reason"]


# ---- Instagram: no captions, no model ----------------------------------------------------

def test_video_without_captions_uses_whisper_alone_and_makes_no_model_call(tmp_path):
    settings = make_settings(tmp_path)
    messages = []

    def refuse(user, n):
        raise AssertionError("model called without captions")

    model = FakeModel(refuse)
    run(settings, captions=no_captions, segments=segments_of((0.0, "reel words")), client=model, messages=messages)
    assert model.calls == []
    note = saved(settings)[1]
    assert note["transcript"] == "reel words"
    assert "Transcript: whisper" in note["text"].split("\n")
    assert "transcript_captions" not in note and "transcript_whisper" not in note
    assert "no usable captions; using whisper" in messages
    [event] = audit_events(settings, "transcript_merge")
    assert (event["windows"], event["merged"], event["fallback"]) == (0, 0, 0)
    assert "no usable captions" in event["reason"]


def test_instagram_url_never_builds_a_model_client(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    monkeypatch.setattr(cli, "make_client", lambda s: pytest.fail("no client for a video without captions"))
    ingest(settings, "https://www.instagram.com/reel/ABC123/", mode="combined", download=fake_download,
           captions=no_captions, transcribe_segments=segments_of((0.0, "reel")), progress=lambda m: None)
    assert saved(settings)[1]["transcript"] == "reel"


# ---- storage: stale keys, search and get use the merged text only ----------------------

def test_reingest_in_another_mode_removes_the_stale_originals(tmp_path):
    settings = make_settings(tmp_path)
    run(settings, captions=captions_of((0.0, "cap")), segments=segments_of((0.0, "wh")), client=FakeModel())
    assert saved(settings)[1]["transcript_captions"] == "cap"
    ingest(dataclasses.replace(settings, transcript_mode="whisper"), URL, mode="whisper",
           download=fake_download, transcribe=lambda p, s, progress=print: "plain whisper",
           progress=lambda m: None)
    note = saved(settings)[1]
    assert note["id"] == "note-002" and note["transcript"] == "plain whisper"
    assert "transcript_captions" not in note and "transcript_whisper" not in note


def test_search_and_get_use_only_the_merged_transcript(tmp_path):
    settings = make_settings(tmp_path)
    run(settings, captions=captions_of((0.0, "captionword")), segments=segments_of((0.0, "whisperword")),
        client=FakeModel(lambda user, n: "mergedword"))
    assert tools.search_notes(settings.notes_path, "whisperword") == []
    assert tools.search_notes(settings.notes_path, "captionword") == []
    assert [r["id"] for r in tools.search_notes(settings.notes_path, "mergedword")] == ["note-002"]
    assert tools.get_transcript(settings.notes_path, "note-002") == "mergedword"


def test_one_transcript_merge_event_per_video(tmp_path):
    settings = make_settings(tmp_path)
    run(settings, captions=captions_of((0.0, "a")), segments=segments_of((0.0, "b")), client=FakeModel())
    run(settings, captions=no_captions, segments=segments_of((0.0, "c")), client=FakeModel(), url="https://youtu.be/zzz999")
    assert len(audit_events(settings, "transcript_merge")) == 2


def test_web_note_view_returns_the_originals_and_the_merged_text(tmp_path):
    settings = make_settings(tmp_path)
    run(settings, captions=captions_of((0.0, "cap")), segments=segments_of((0.0, "wh")),
        client=FakeModel(lambda user, n: "wh"))
    note = web.App.note(SimpleNamespace(settings=settings), "note-002")
    assert note["transcript"] == "wh"
    assert note["transcript_captions"] == "cap" and note["transcript_whisper"] == "wh"


# ---- API and CLI ----------------------------------------------------------------------------

def test_api_accepts_combined_and_the_job_keeps_it(tmp_path):
    settings = make_settings(tmp_path)
    seen = []

    def recording(cfg, url, *, mode=None, progress=print):
        seen.append(mode)
        return "note-009"

    server = web.make_server(settings, client=FakeModel(), ingest_fn=recording)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        body = json.dumps({"text": URL, "mode": "combined"}).encode()
        conn.request("POST", "/api/ingest", body=body, headers={
            "Host": f"127.0.0.1:{port}", "Content-Type": "application/json", "Content-Length": str(len(body))})
        reply = conn.getresponse()
        created = json.loads(reply.read())
        conn.close()
        assert reply.status == 200 and created["jobs"][0]["mode"] == "combined"
        for _ in range(200):
            if seen:
                break
            threading.Event().wait(0.05)
        assert seen == ["combined"]
    finally:
        server.shutdown()
        server.server_close()
        server.app.close()


def test_cli_mode_flag_accepts_combined(tmp_path, monkeypatch, capsys):
    settings = make_settings(tmp_path)
    seen = []

    def fake_ingest(settings, url, *, mode=None, **kwargs):
        seen.append(mode)
        return tools.add_or_replace_note(settings.notes_path, source=f"Source: {url}", title="Talk",
                                         text=f"Source: {url}\nUploader: \nTranscript: combined (0 of 0 windows merged)\n\n",
                                         transcript="ok", tags=["youtube"])

    monkeypatch.setattr(cli, "ingest", fake_ingest)
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    assert cli.main(["ingest", "--mode", "combined", URL]) == 0
    assert seen == ["combined"]
    assert "transcript: combined (0 of 0 windows merged)" in capsys.readouterr().out


def test_transcript_mode_env_accepts_combined_and_default_stays_captions(monkeypatch):
    monkeypatch.delenv("TRANSCRIPT_MODE", raising=False)
    assert load_settings().transcript_mode == "captions"
    monkeypatch.setenv("TRANSCRIPT_MODE", "combined")
    assert load_settings().transcript_mode == "combined"


# ---- caption parsing keeps start times ------------------------------------------------------

def test_json3_lines_keep_the_start_time_of_their_first_event():
    text = json.dumps({"events": [
        {"tStartMs": 0, "segs": [{"utf8": "first"}]},
        {"tStartMs": 2500, "segs": [{"utf8": "first words\nsecond"}]},
        {"tStartMs": 4000, "aAppend": 1, "segs": [{"utf8": " more"}]},
    ]})
    lines = parse_json3_timed(text)
    assert lines[0] == (0.0, "first words") and lines[1] == (2.5, "second more")


def test_merge_window_size_is_two_minutes():
    assert merge.WINDOW_SECONDS == 120
