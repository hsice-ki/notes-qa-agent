"""Ingest a YouTube or Instagram link: download audio, transcribe it, save a searchable note.

Also finds the single-video links in pasted text, and tells which video a link points to so a
saved note is found again whatever URL form it was saved with.
"""

import json
import re
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from agent.config import Settings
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


def download_audio(url: str, workdir: Path) -> tuple[Path, dict]:
    """Download the best audio into workdir. No cookies, no login, one video only."""
    import yt_dlp

    opts = {
        "format": "bestaudio/best",
        "noplaylist": True,
        # Regexes over extractor names: only YouTube and Instagram. No generic extractor.
        "allowed_extractors": ["youtube.*", "instagram.*"],
        "outtmpl": str(Path(workdir) / "%(id)s.%(ext)s"),
        "restrictfilenames": True,
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
    return path, info


def transcribe(path: Path, settings: Settings, progress=print) -> str:
    """Local Whisper transcript, one line per segment."""
    from faster_whisper import WhisperModel

    settings.whisper_dir.mkdir(parents=True, exist_ok=True)
    model = WhisperModel(
        settings.whisper_model,
        device="auto",
        compute_type="int8",
        download_root=str(settings.whisper_dir),
    )
    segments, info = model.transcribe(str(path), vad_filter=True)
    lines = []
    reported = -10
    for segment in segments:
        text = segment.text.strip()
        if text:
            lines.append(text)
        if info.duration:
            percent = int(min(segment.end / info.duration, 1.0) * 100)
            if percent >= reported + 10:
                progress(f"transcribing: {percent}%")
                reported = percent
    return "\n".join(lines)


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


def ingest(settings: Settings, url: str, *, download=download_audio, transcribe=transcribe,
           progress=print) -> str:
    """Ingest one link. Returns the note id. Nothing is written if the transcript is empty.

    A video that is already saved, under any URL form, has its note replaced: the id and tags stay.
    """
    url = validate_url(url)
    source = "youtube" if urlsplit(url).hostname in YOUTUBE_HOSTS else "instagram"
    key = video_key(url)
    # The temp folder holds the audio until transcription finishes, then it is removed.
    with tempfile.TemporaryDirectory() as workdir:
        progress("downloading audio")
        media, info = download(url, Path(workdir))
        progress("transcribing")
        transcript = transcribe(media, settings, progress)
    if not transcript.strip():
        raise ValueError("transcript is empty; nothing was saved")

    description = (info.get("description") or "")[:MAX_DESCRIPTION]
    text = f"Source: {url}\nUploader: {info.get('uploader') or ''}\n\n{description}"
    return add_or_replace_note(
        settings.notes_path,
        source=f"Source: {url}",
        is_same=(lambda first: _source_key(first) == key) if key else None,
        title=_title(info, url, source),
        text=text,
        transcript=transcript,
        tags=[source],
    )
