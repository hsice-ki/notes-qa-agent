"""Settings come from environment variables and are authoritative."""

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    model: str
    base_url: str
    data_dir: Path
    fixtures: Path
    whisper_model: str = "large-v3-turbo"
    whisper_dir: Path = ROOT / "data" / "models"
    web_host: str = "127.0.0.1"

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
    )
