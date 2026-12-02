"""Ingest a YouTube or Instagram link: download audio, transcribe it, save a searchable note."""

import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from agent.config import Settings
from agent.tools import add_or_replace_note

YOUTUBE_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"})
INSTAGRAM_HOSTS = frozenset({"instagram.com", "www.instagram.com"})
ALLOWED_HOSTS = YOUTUBE_HOSTS | INSTAGRAM_HOSTS
MAX_DESCRIPTION = 2000
MAX_TITLE = 80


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


def ingest(settings: Settings, url: str, *, download=download_audio, transcribe=transcribe,
           progress=print) -> str:
    """Ingest one link. Returns the note id. Nothing is written if the transcript is empty."""
    url = validate_url(url)
    source = "youtube" if urlsplit(url).hostname in YOUTUBE_HOSTS else "instagram"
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
        title=_title(info, url, source),
        text=text,
        transcript=transcript,
        tags=[source],
    )
