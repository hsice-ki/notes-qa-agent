"""Ingest a YouTube or Instagram link and save a searchable note with its transcript.

Transcript source: "captions" reads the video's own captions (uploaded, else automatic in the
original spoken language) and uses Whisper only when there are none; "whisper" always downloads
the audio and transcribes it; "combined" (experimental) does both and lets the local model merge
them, window by window. Also finds the single-video links in pasted text, and tells which video a link points to so a
saved note is found again whatever URL form it was saved with.
"""

import json
import re
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from agent import audit, merge
from agent.config import Settings, validate_mode
from agent.tools import add_or_replace_note

YOUTUBE_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"})
INSTAGRAM_HOSTS = frozenset({"instagram.com", "www.instagram.com"})
ALLOWED_HOSTS = YOUTUBE_HOSTS | INSTAGRAM_HOSTS
MAX_DESCRIPTION = 2000
MAX_TITLE = 80
_ID = re.compile(r"[A-Za-z0-9_-]+")
_TOKEN = re.compile(r"[^\s<>\[\](){}\"'`|,]+")  # text between spaces, commas, brackets, quotes and backticks
_GLUED = re.compile(r"(?=https?://)", re.IGNORECASE)  # "see:https://..." or two links run together
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_BARE_HOST = re.compile(r"(?:www\.|(?:[a-z0-9-]+\.)+[a-z]{2,}(?::\d+)?/)", re.IGNORECASE)  # a path or www., so "node.js" is not a link
_TRIM = ".,;:!?*~。，、！？"  # punctuation that can end a pasted link but is never part of one
MAX_CAPTION_BYTES = 5 * 1024 * 1024
_SOUND_CUE = re.compile(r"\[[^\]]*\]")  # sound cues in captions, such as [Music] or [Applause]
_NOTE_SYMBOLS = str.maketrans({"\u266a": " ", "\u266b": " "})  # music notes in captions


def validate_url(url) -> str:
    """Accept only https links to the allowed hosts. yt-dlp would otherwise reach any address."""
    if not isinstance(url, str) or not url or any(c.isspace() or ord(c) < 32 for c in url):
        raise ValueError("not a valid URL")
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise ValueError("only https URLs are allowed")
    if "@" in parts.netloc or ":" in parts.netloc:
        raise ValueError("URLs with a username, password or port are not allowed")
    if parts.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"host not allowed: {parts.hostname}")
    return url


def _base_opts() -> dict:
    """yt-dlp options shared by every fetch. No cookies, no login, one video only."""
    return {
        "noplaylist": True,
        # Regexes over extractor names: only YouTube and Instagram. No generic extractor.
        "allowed_extractors": ["youtube.*", "instagram.*"],
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
    }


def download_audio(url: str, workdir: Path) -> tuple[Path, dict]:
    """Download the best audio into workdir."""
    import yt_dlp

    opts = _base_opts() | {
        "format": "bestaudio/best",
        "outtmpl": str(Path(workdir) / "%(id)s.%(ext)s"),
        "restrictfilenames": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
    return path, info


def _caption_host_ok(url: str) -> bool:
    """Caption files are fetched only over https from youtube.com or its subdomains."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    return (parts.scheme == "https" and "@" not in parts.netloc and ":" not in parts.netloc
            and (host == "youtube.com" or host.endswith(".youtube.com")))


def caption_tracks(info: dict) -> list[tuple[str, str]]:
    """(label, json3 URL) of each caption track to try, best first. Never a machine translation:
    uploaded captions in the video's language, then automatic captions in its original language."""
    lang = str(info.get("language") or "").lower()
    uploaded = info.get("subtitles") or {}
    automatic = info.get("automatic_captions") or {}
    tracks = []
    if lang:
        tracks += [("captions (uploaded)", uploaded[k]) for k in uploaded
                   if k != "live_chat" and (k.lower() == lang or k.lower().startswith(lang + "-"))]
    originals = [k for k in automatic if k.lower().endswith("-orig")]  # yt-dlp names the original this way
    if not originals and lang:
        originals = [k for k in automatic if k.lower() == lang]
    tracks += [("captions (automatic)", automatic[k]) for k in originals[:1]]
    found = []
    for label, formats in tracks:
        for fmt in formats or []:
            if isinstance(fmt, dict) and fmt.get("ext") == "json3" and isinstance(fmt.get("url"), str):
                try:
                    if _caption_host_ok(fmt["url"]):
                        found.append((label, fmt["url"]))
                except ValueError:
                    pass  # a malformed URL is not a caption file
                break
    return found


def _seconds(value) -> float:
    return float(value) / 1000 if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def parse_json3_timed(text: str) -> list[tuple[float, str]]:
    """(start seconds, caption line) from a YouTube json3 file. Rolling repeats and sound cues are removed.
    A line keeps the start time of the event where it first appeared."""
    data = json.loads(text)
    events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(events, list):
        raise ValueError("caption file has no events")
    lines: list[tuple[float, str]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        start = _seconds(event.get("tStartMs"))
        raw = "".join(str(seg.get("utf8", "")) for seg in event.get("segs") or [] if isinstance(seg, dict))
        continued = bool(event.get("aAppend")) and not raw.startswith("\n")  # goes on the last line
        for i, piece in enumerate(raw.split("\n")):
            piece = " ".join(_SOUND_CUE.sub(" ", piece.translate(_NOTE_SYMBOLS)).split())
            if not piece:
                continue
            if continued and i == 0 and lines:
                lines[-1] = (lines[-1][0], f"{lines[-1][1]} {piece}")
            elif lines and piece == lines[-1][1]:
                continue
            elif lines and piece.startswith(lines[-1][1] + " "):  # rolling: the new text extends the last line
                lines[-1] = (lines[-1][0], piece)
            else:
                lines.append((start, piece))
    return lines


def parse_json3(text: str) -> str:
    """Caption lines from a YouTube json3 file, one per line, without times."""
    return "\n".join(line for _, line in parse_json3_timed(text))


def read_captions(ydl, info: dict, progress=print) -> tuple[str, list[tuple[float, str]]] | None:
    """(label, timed caption lines) from the first track that has text, or None. Failures are reported, not raised."""
    for label, caption_url in caption_tracks(info):
        try:
            with ydl.urlopen(caption_url) as reply:
                raw = reply.read(MAX_CAPTION_BYTES + 1)
            if len(raw) > MAX_CAPTION_BYTES:
                raise ValueError("file too large")
            lines = parse_json3_timed(raw.decode("utf-8"))
        except Exception as exc:  # captions are optional: any failure tries the next track, then Whisper
            progress(f"{label} could not be read: {exc}")
            continue
        if lines:
            return label, lines
        progress(f"{label} is empty")
    return None


def fetch_captions(url: str, progress=print) -> tuple[dict, tuple[str, list[tuple[float, str]]] | None]:
    """Video info and its captions. Downloads no audio. Returns (info, (label, timed lines) or None)."""
    import yt_dlp

    with yt_dlp.YoutubeDL(_base_opts()) as ydl:
        info = ydl.extract_info(url, download=False)
        return info, read_captions(ydl, info, progress)


def transcribe_segments(path: Path, settings: Settings, progress=print) -> list[tuple[float, str]]:
    """Local Whisper segments: (start seconds, text), in order. Empty segments are dropped."""
    from faster_whisper import WhisperModel

    settings.whisper_dir.mkdir(parents=True, exist_ok=True)
    model = WhisperModel(
        settings.whisper_model,
        device="auto",
        compute_type="int8",
        download_root=str(settings.whisper_dir),
    )
    segments, info = model.transcribe(str(path), vad_filter=True)
    pieces = []
    reported = -10
    for segment in segments:
        text = segment.text.strip()
        if text:
            pieces.append((float(segment.start), text))
        if info.duration:
            percent = int(min(segment.end / info.duration, 1.0) * 100)
            if percent >= reported + 10:
                progress(f"transcribing: {percent}%")
                reported = percent
    return pieces


def transcribe(path: Path, settings: Settings, progress=print) -> str:
    """Local Whisper transcript, one line per segment."""
    return "\n".join(text for _, text in transcribe_segments(path, settings, progress))


def transcript_label(text: str) -> str:
    """Transcript source named in a note's header, such as "whisper"; "" if the note does not say."""
    for line in text.split("\n", 3)[:3]:
        if line.startswith("Transcript: "):
            return line[len("Transcript: "):].strip()
    return ""


def saved_transcript_label(notes_path: Path, note_id: str) -> str:
    for note in json.loads(Path(notes_path).read_text(encoding="utf-8")):
        if note.get("id") == note_id:
            return transcript_label(str(note.get("text", "")))
    return ""


def _title(info: dict, url: str, source: str) -> str:
    title = (info.get("title") or "").strip() or url
    if source == "instagram" and title.startswith("Video by "):
        for line in (info.get("description") or "").splitlines():
            if line.strip():
                return line.strip()[:MAX_TITLE]
    return title


def _classify(url: str) -> tuple[str, str] | None:
    """(video key, canonical https URL) for a single-video link; None for anything else.

    The key is the same for every URL form of one video, so it finds a note saved with any form.
    """
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or "@" in parts.netloc or ":" in parts.netloc:
        return None
    segs = [s for s in parts.path.split("/") if s]
    if host in YOUTUBE_HOSTS:
        if host == "youtu.be" and len(segs) == 1:
            vid = segs[0]
        elif segs == ["watch"]:
            vid = parse_qs(parts.query).get("v", [""])[0]
        elif len(segs) == 2 and segs[0] in ("shorts", "live"):
            vid = segs[1]
        else:
            return None
        if not _ID.fullmatch(vid):
            return None
        found = (f"youtube:{vid}", f"https://www.youtube.com/watch?v={vid}")
    elif host in INSTAGRAM_HOSTS:
        if len(segs) == 2 and segs[0] in ("reel", "reels", "p", "tv"):
            kind, code = segs[0], segs[1]
        elif len(segs) == 3 and segs[1] == "reel":  # /USER/reel/CODE
            kind, code = "reel", segs[2]
        else:
            return None
        if not _ID.fullmatch(code):
            return None
        kind = "reel" if kind == "reels" else kind
        found = (f"instagram:{code}", f"https://www.instagram.com/{kind}/{code}/")
    else:
        return None
    try:
        validate_url(found[1])
    except ValueError:
        return None
    return found


def video_key(url: str) -> str | None:
    """Identity of the video a link points to, or None if it is not a single video."""
    found = _classify(url)
    return found[0] if found else None


def _source_key(first_line: str) -> str | None:
    prefix = "Source: "
    if not first_line.startswith(prefix):
        return None
    return video_key(first_line[len(prefix):].strip())


def saved_video_notes(notes_path: Path) -> dict[str, str]:
    """Video key -> id of the saved note for that video (the first one, if there are several)."""
    found: dict[str, str] = {}
    for note in json.loads(Path(notes_path).read_text(encoding="utf-8")):
        key = _source_key(str(note.get("text", "")).split("\n", 1)[0])
        if key is not None:
            found.setdefault(key, note["id"])
    return found


def extract_video_links(text: str) -> tuple[list[str], int]:
    """Single-video links in `text`: one canonical https URL per video, in first-seen order,
    and the number of other links that were ignored. A repeat of a video is not counted."""
    urls: list[str] = []
    seen: set[str] = set()
    ignored = 0
    for token in (part for run in _TOKEN.findall(text) for part in _GLUED.split(run)):
        token = token.strip(_TRIM)
        if _SCHEME.match(token):
            candidate = token
        elif _BARE_HOST.match(token):  # a bare host such as youtu.be/ID; e-mail addresses do not match
            candidate = "https://" + token
        else:
            continue
        found = _classify(candidate)
        if found is None:
            ignored += 1
        elif found[0] not in seen:
            seen.add(found[0])
            urls.append(found[1])
    return urls, ignored


def _combined(settings: Settings, url: str, found, media: Path, transcribe_segments, client, progress):
    """(label, transcript, originals) for combined mode. Whisper always runs. The model runs only when
    the video has captions; without them the Whisper text is the transcript and the job says so."""
    segments = transcribe_segments(media, settings, progress)
    whisper_text = "\n".join(text for _, text in segments)
    if not found:
        audit.log(settings.audit_path, "transcript_merge", url=url, windows=0, merged=0, fallback=0,
                  reason="no usable captions; Whisper only")
        return "whisper", whisper_text, None
    caption_lines = found[1]
    if client is None:
        from agent.__main__ import make_client  # imported here: __main__ imports this module

        client = make_client(settings)
    result = merge.merge(client, settings, caption_lines, segments, progress)
    audit.log(settings.audit_path, "transcript_merge", url=url, windows=result.windows, merged=result.merged,
              fallback=result.windows - result.merged, reason=result.reason)
    originals = {"transcript_captions": "\n".join(text for _, text in caption_lines),
                 "transcript_whisper": whisper_text}
    label = f"combined ({result.merged} of {result.windows} windows merged)"
    return label, result.text, originals


def ingest(settings: Settings, url: str, *, mode: str | None = None, download=download_audio,
           transcribe=transcribe, transcribe_segments=transcribe_segments, captions=fetch_captions,
           client=None, progress=print) -> str:
    """Ingest one link. Returns the note id. Nothing is written if the transcript is empty.

    `mode` is "captions", "whisper" or "combined"; None uses settings.transcript_mode. In captions and
    combined mode a video without usable captions is transcribed with Whisper, and progress says so.
    Combined mode asks the model through `client` (None: the configured LM Studio client).
    A video that is already saved, under any URL form, has its note replaced: the id and tags stay.
    """
    url = validate_url(url)
    mode = validate_mode(mode or settings.transcript_mode)
    source = "youtube" if urlsplit(url).hostname in YOUTUBE_HOSTS else "instagram"
    key = video_key(url)
    label, transcript, originals = "", "", None
    # The temp folder holds the audio until transcription finishes, then it is removed.
    with tempfile.TemporaryDirectory() as workdir:
        info, found = {}, None
        if mode in ("captions", "combined"):
            progress("looking for captions")
            info, found = captions(url, progress)
            if not found:
                progress("no usable captions; using whisper")
        if mode == "captions" and found:
            label, lines = found
            transcript = "\n".join(text for _, text in lines)
        else:
            progress("downloading audio")
            media, info = download(url, Path(workdir))
            progress("transcribing")
            if mode == "combined":
                label, transcript, originals = _combined(settings, url, found, media, transcribe_segments,
                                                         client, progress)
            else:
                label = "whisper"
                transcript = transcribe(media, settings, progress)
    if not transcript.strip():
        raise ValueError("transcript is empty; nothing was saved")

    description = (info.get("description") or "")[:MAX_DESCRIPTION]
    text = (f"Source: {url}\nUploader: {info.get('uploader') or ''}\nTranscript: {label}\n\n"
            f"{description}")
    return add_or_replace_note(
        settings.notes_path,
        source=f"Source: {url}",
        is_same=(lambda first: _source_key(first) == key) if key else None,
        title=_title(info, url, source),
        text=text,
        transcript=transcript,
        tags=[source],
        originals=originals,
    )
