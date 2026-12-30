"""Settings come from environment variables and are authoritative."""

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_MODES = ("captions", "whisper")  # captions: YouTube captions, Whisper if none; whisper: always


@dataclass(frozen=True)
class Settings:
    model: str
    base_url: str
    data_dir: Path
    fixtures: Path
    whisper_model: str = "large-v3-turbo"
    whisper_dir: Path = ROOT / "data" / "models"
    web_host: str = "127.0.0.1"
    transcript_max_chars: int = 24000
    embedding_model: str = "text-embedding-nomic-embed-text-v1.5"
    transcript_mode: str = "captions"

    @property
    def notes_path(self) -> Path:
        """Working copy of the notes, so tag writes never modify the fixture file."""
        path = self.data_dir / "notes.json"
        if not path.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.fixtures, path)
        return path

    @property
    def audit_path(self) -> Path:
        return self.data_dir / "audit.jsonl"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    @property
    def vectors_path(self) -> Path:
        """Cached note embeddings. Safe to delete; the next search builds it again."""
        return self.data_dir / "note_vectors.json"

    @property
    def jobs_path(self) -> Path:
        """Ingest job list, so queued and running jobs survive a restart."""
        return self.data_dir / "jobs.json"


MIN_TRANSCRIPT_MAX_CHARS = 1500  # room for one 1200-character passage plus its label and header


def _transcript_max_chars() -> int:
    raw = os.getenv("TRANSCRIPT_MAX_CHARS", "24000").strip()
    try:
        value = int(raw)
    except ValueError:
        raise ValueError("TRANSCRIPT_MAX_CHARS must be a whole number") from None
    if value < MIN_TRANSCRIPT_MAX_CHARS:
        raise ValueError(f"TRANSCRIPT_MAX_CHARS must be at least {MIN_TRANSCRIPT_MAX_CHARS}")
    return value


def validate_mode(mode: str) -> str:
    if mode not in TRANSCRIPT_MODES:
        raise ValueError(f"transcript mode must be one of: {', '.join(TRANSCRIPT_MODES)}")
    return mode


def _transcript_mode() -> str:
    try:
        return validate_mode((os.getenv("TRANSCRIPT_MODE") or "captions").strip())
    except ValueError:
        raise ValueError(f"TRANSCRIPT_MODE must be one of: {', '.join(TRANSCRIPT_MODES)}") from None


def load_settings() -> Settings:
    data_dir = Path(os.getenv("DATA_DIR", ROOT / "data"))
    return Settings(
        model=os.getenv("MODEL_NAME", "google/gemma-4-12b-qat"),
        base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
        data_dir=data_dir,
        fixtures=Path(os.getenv("FIXTURES_PATH", ROOT / "fixtures" / "notes.json")),
        whisper_model=os.getenv("WHISPER_MODEL", "large-v3-turbo"),
        whisper_dir=Path(os.getenv("WHISPER_DIR", data_dir / "models")),
        web_host=os.getenv("WEB_HOST", "127.0.0.1"),
        transcript_max_chars=_transcript_max_chars(),
        embedding_model=os.getenv("EMBEDDING_MODEL") or "text-embedding-nomic-embed-text-v1.5",
        transcript_mode=_transcript_mode(),
    )
