"""The repository is public. Tracked files must not hold local paths, private addresses or real emails."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"uv.lock", "tests/test_no_personal_data.py"}
PATTERNS = {
    "user folder": re.compile(r"(?:[a-z]:|(?<![\w.])|(?<![\w.])/[a-z])[\\/]+(?:users|home)[\\/]+\w", re.I),
    "private network address": re.compile(
        r"(?<![\d.])(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])"),
    # example.com and .example are reserved for examples; the tests also use user@youtube.com links
    "email address": re.compile(
        r"[\w.+-]+@(?!example\.com|(?:www\.)?youtube\.com)[\w-]+\.(?!example\b)[a-z]{2,}", re.I),
}


def find(text: str) -> list[str]:
    # Random bytes in an image can look like an email or an address, but not like a folder path.
    names = ["user folder"] if "\0" in text else list(PATTERNS)
    return [f"{name}: {m.group()}" for name in names for m in PATTERNS[name].finditer(text)]


def test_tracked_files_hold_no_personal_data():
    names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.splitlines()
    assert names
    found = {}
    for name in set(names) - SKIP:
        path = ROOT / name
        if path.exists():
            hits = find(path.read_bytes().decode("utf-8", errors="ignore"))
            if hits:
                found[name] = hits
    assert found == {}


@pytest.mark.parametrize("text", [
    r"C:\Users\someone\notes", "c:/Users/someone", r"C:\\Users\\someone", "/home/someone/x",
    "/c/Users/someone", "GIF89a\0 /home/someone", "http://192.168.1.20:1234", "10.0.0.5", "172.20.1.1", "a.person@mail.net",
])
def test_the_patterns_catch(text):
    assert find(text)


@pytest.mark.parametrize("text", [
    "http://localhost:1234", "127.0.0.1", "0.0.0.0", "/app/data", "admin@example.com", "8.2.4",
    "youtube.com/watch", "version 10.2.1", "GIF89a\0 q@l.LT",
])
def test_the_patterns_allow(text):
    assert not find(text)
