"""The owner's .env holds secrets. It must stay out of git and Docker. This never opens .env."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_env_file_is_ignored_by_git_and_docker():
    for name in (".gitignore", ".dockerignore"):
        lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
        assert ".env" in lines and ".env.*" in lines, name


def test_env_file_is_not_tracked():
    tracked = subprocess.run(["git", "ls-files", ".env"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout
    assert tracked == ""


def test_env_example_holds_no_notion_values():
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "NOTION_TOKEN=" in lines and "NOTION_DATABASE_ID=" in lines
