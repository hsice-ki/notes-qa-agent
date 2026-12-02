"""Read-only Notion inbox sync: `python -m agent sync-notion`. Standard library only.

The only requests in this file are POST /v1/databases/{id}/query and GET /v1/blocks/{id}/children,
both to https://api.notion.com. Nothing here writes to Notion. Secrets come from the environment
only and never reach output, the audit log or a note.
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import quote, urlencode

from agent import audit, tools
from agent.config import Settings

API_HOST = "https://api.notion.com"
NOTION_VERSION = "2022-06-28"
PAGE_SIZE = 100
MAX_DEPTH = 4  # nesting levels of child blocks that are read
MAX_RETRIES = 3  # HTTP 429 retries per request
MAX_WAIT = 60.0  # seconds; a Retry-After above this is capped
TOKEN_VAR = "NOTION_TOKEN"
DATABASE_VAR = "NOTION_DATABASE_ID"
TRANSCRIPT_HEADING = "transcript"
TEXT_BLOCKS = frozenset({
    "paragraph", "heading_1", "heading_2", "heading_3", "bulleted_list_item",
    "numbered_list_item", "to_do", "quote", "code", "callout",
})
HEADING_LEVELS = {"heading_1": 1, "heading_2": 2, "heading_3": 3}
NO_CHILD_READS = frozenset({"child_page", "child_database"})  # other pages, not this page's text
_ID = re.compile(r"[0-9a-fA-F-]{32,36}")

# transport(method, url, headers, body) -> (status, response headers, parsed JSON body)
Transport = Callable[[str, str, dict, "dict | None"], tuple]


class NotionError(Exception):
    """A message here never contains the token, the database ID or a URL."""


@dataclass(frozen=True)
class NotionConfig:
    token: str = field(repr=False)
    database_id: str = field(repr=False)


def read_config(env) -> tuple["NotionConfig | None", list[str]]:
    token = (env.get(TOKEN_VAR) or "").strip()
    database_id = (env.get(DATABASE_VAR) or "").strip()
    missing = [name for name, value in ((TOKEN_VAR, token), (DATABASE_VAR, database_id)) if not value]
    if missing:
        return None, missing
    if not _ID.fullmatch(database_id):
        raise NotionError(f"{DATABASE_VAR} is not a Notion ID (32 hex characters). See .env.example.")
    return NotionConfig(token=token, database_id=database_id), []


def _scrub(text: str, config: NotionConfig) -> str:
    for secret in (config.token, config.database_id, config.database_id.replace("-", "")):
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text


def _json(raw: bytes) -> dict:
    try:
        data = json.loads(raw or b"{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # a redirect would send the token somewhere else


_OPENER = urllib.request.build_opener(_NoRedirects)


def urllib_transport(method: str, url: str, headers: dict, body: "dict | None") -> tuple:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _OPENER.open(request, timeout=30) as response:
            return response.status, dict(response.headers), _json(response.read())
    except urllib.error.HTTPError as exc:  # HTTP errors are replies, not failures here
        try:
            raw = exc.read()
        except OSError:
            raw = b""
        return exc.code, dict(exc.headers or {}), _json(raw)
    except (urllib.error.URLError, OSError):
        raise NotionError("could not reach Notion") from None


def _retry_after(headers: dict) -> float:
    lowered = {str(k).lower(): v for k, v in headers.items()}
    try:
        seconds = float(lowered.get("retry-after", 1))
    except (TypeError, ValueError):
        seconds = 1.0
    return min(max(seconds, 0.0), MAX_WAIT)


class NotionClient:
    """Exactly two read requests. Nothing else is built."""

    def __init__(self, config: NotionConfig, transport: Transport, sleep=time.sleep):
        self._config = config
        self._transport = transport
        self._sleep = sleep

    def query_database(self, cursor: "str | None") -> dict:
        path = f"/v1/databases/{quote(self._config.database_id, safe='')}/query"
        body: dict = {"page_size": PAGE_SIZE}
        if cursor:
            body["start_cursor"] = cursor
        return self._call("POST", path, body)

    def block_children(self, block_id: str, cursor: "str | None") -> dict:
        params = {"page_size": PAGE_SIZE}
        if cursor:
            params["start_cursor"] = cursor
        path = f"/v1/blocks/{quote(block_id, safe='')}/children?{urlencode(params)}"
        return self._call("GET", path, None)

    def _call(self, method: str, path: str, body: "dict | None") -> dict:
        headers = {
            "Authorization": "Bearer " + self._config.token,
            "Notion-Version": NOTION_VERSION,
            "Accept": "application/json",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        for attempt in range(MAX_RETRIES + 1):
            status, response_headers, data = self._transport(method, API_HOST + path, headers, body)
            if status == 429:
                if attempt == MAX_RETRIES:
                    raise NotionError("Notion rate limit did not clear after retries")
                self._sleep(_retry_after(response_headers))
                continue
            if status != 200:
                raise NotionError(f"Notion returned HTTP {status}")
            if not isinstance(data, dict):
                raise NotionError("Notion returned an unexpected reply")
            return data
        raise NotionError("unreachable")


def _plain(rich_text) -> str:
    if not isinstance(rich_text, list):
        return ""
    return "".join(item.get("plain_text", "") for item in rich_text if isinstance(item, dict))


def _title(page: dict) -> str:
    props = page.get("properties") or {}
    prop = next((p for p in props.values() if isinstance(p, dict) and p.get("type") == "title"), None)
    return _plain((prop or {}).get("title")).strip() or "Untitled"


def _tags(page: dict) -> list[str]:
    prop = (page.get("properties") or {}).get("Tags")
    names = []
    if isinstance(prop, dict) and prop.get("type") == "multi_select":
        names = [o.get("name", "") for o in prop.get("multi_select") or [] if isinstance(o, dict)]
    tags = []
    for name in ["notion", *names]:
        name = name.strip()
        if name and name not in tags:
            tags.append(name)
    return tags


def page_text(client: NotionClient, page_id: str) -> tuple[list[str], list[str]]:
    """Return (text lines, transcript lines) for one page, read through its blocks."""
    text: list[str] = []
    transcript: list[str] = []
    open_level: list[int] = []  # level of the heading that opened the Transcript section

    def walk(parent_id: str, depth: int, forced: bool = False) -> None:
        cursor = None
        while True:
            data = client.block_children(parent_id, cursor)
            for block in data.get("results") or []:
                if isinstance(block, dict):
                    handle(block, depth, forced)
            if not data.get("has_more"):
                return
            cursor = data.get("next_cursor")
            if not cursor:
                raise NotionError("Notion paging ended without a cursor")

    def handle(block: dict, depth: int, forced: bool) -> None:
        kind = block.get("type", "")
        body = block.get(kind) or {}
        line = _plain(body.get("rich_text")).strip()
        if kind in HEADING_LEVELS:
            level = HEADING_LEVELS[kind]
            if open_level and level <= open_level[0]:
                open_level.clear()
            if line.casefold() == TRANSCRIPT_HEADING:
                open_level[:] = [level]
                return
        elif kind == "toggle" and line.casefold() == TRANSCRIPT_HEADING:
            if block.get("has_children") and depth < MAX_DEPTH:
                walk(block["id"], depth + 1, forced=True)
            return
        if kind in TEXT_BLOCKS and line:
            (transcript if forced or open_level else text).append(line)
        if block.get("has_children") and depth < MAX_DEPTH and kind not in NO_CHILD_READS:
            walk(block["id"], depth + 1, forced)

    walk(page_id, 1)
    return text, transcript


def sync_pages(client: NotionClient, config: NotionConfig, notes_path) -> tuple[int, int]:
    """Read every page in the database and save it as a note. Returns (synced, skipped)."""
    synced = skipped = 0
    cursor = None
    while True:
        data = client.query_database(cursor)
        for page in data.get("results") or []:
            url = page.get("url") if isinstance(page, dict) else None
            if not isinstance(url, str) or not url.startswith("https://"):
                skipped += 1  # the source line is what makes re-sync replace, so a page needs one
                continue
            text_lines, transcript_lines = page_text(client, page["id"])
            source = _scrub(f"Source: {url}", config)
            text = "\n".join([source, "", *text_lines])
            tools.add_or_replace_note(
                notes_path,
                source=source,
                title=_scrub(_title(page), config),
                text=_scrub(text, config),
                transcript=_scrub("\n".join(transcript_lines), config),
                tags=_tags(page),
            )
            synced += 1
        if not data.get("has_more"):
            return synced, skipped
        cursor = data.get("next_cursor")
        if not cursor:
            raise NotionError("Notion paging ended without a cursor")


def cmd_sync_notion(settings: Settings, env=None, transport: "Transport | None" = None,
                    sleep=time.sleep) -> int:
    env = os.environ if env is None else env
    try:
        config, missing = read_config(env)
    except NotionError as exc:
        print(f"Notion sync: {exc}", file=sys.stderr)
        return 1
    if config is None:
        print(f"Notion sync needs {' and '.join(missing)} set in .env. See .env.example for how to "
              "get them. Then run: uv run --env-file .env python -m agent sync-notion",
              file=sys.stderr)
        return 1
    client = NotionClient(config, transport or urllib_transport, sleep)
    try:
        synced, skipped = sync_pages(client, config, settings.notes_path)
    except Exception as exc:  # any failure is reported without secrets or URLs
        message = _scrub(f"{type(exc).__name__}: {exc}", config)
        audit.log(settings.audit_path, "error", source="notion", message=message)
        print(f"Notion sync failed: {message}", file=sys.stderr)
        return 1
    audit.log(settings.audit_path, "notion_sync", pages=synced, skipped=skipped)
    print(f"Synced {synced} pages from Notion. Skipped {skipped} without a page link.")
    return 0
