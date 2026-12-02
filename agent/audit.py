"""Append-only JSON Lines audit log. Every string is redacted before it is written."""

import json
import pathlib
from datetime import datetime, timezone

from agent.redact import redact


def _clean(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {_clean(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    # Not JSON-native: str() it first, then redact what str() produced.
    return redact(str(value))


def log(path: pathlib.Path, event: str, **data) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": _clean(event),
        **_clean(data),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
