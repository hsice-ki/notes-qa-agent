import json
from urllib.parse import parse_qs, urlsplit

import pytest

from agent import notion, tools, web
from agent.config import Settings

# Fake secrets, built at runtime so no token-shaped literal sits in this file.
TOKEN = "ntn_" + "Q" * 40
DB_ID = "3f" * 16
ENV = {"NOTION_TOKEN": TOKEN, "NOTION_DATABASE_ID": DB_ID}
PAGE_URL = "https://www.notion.so/Starter-" + "1" * 32


class FakeNotion:
    """Answers the two read routes from data given by the test. Records every request."""

    def __init__(self, databases=None, children=None):
        self.databases = databases or {}  # start_cursor ("" for the first page) -> reply
        self.children = children or {}  # (block id, start_cursor) -> reply
        self.queue = []  # replies returned before the routes, for 429 and error tests
        self.requests = []  # (method, path, query, body)

    def __call__(self, method, url, headers, body):
        parts = urlsplit(url)
        self.requests.append((method, parts.path, parts.query, body))
        assert parts.scheme == "https" and parts.netloc == "api.notion.com"
        assert headers["Notion-Version"] == "2022-06-28"
        assert headers["Authorization"] == "Bearer " + TOKEN
        if self.queue:
            return self.queue.pop(0)
        if method == "POST" and parts.path == f"/v1/databases/{DB_ID}/query":
            return 200, {}, self.databases[(body or {}).get("start_cursor", "")]
        if method == "GET" and parts.path.startswith("/v1/blocks/") and parts.path.endswith("/children"):
            block_id = parts.path.split("/")[3]
            cursor = parse_qs(parts.query).get("start_cursor", [""])[0]
            return 200, {}, self.children.get((block_id, cursor), {"results": [], "has_more": False})
        raise AssertionError(f"unexpected request {method} {parts.path}")


def rich(text):
    return [{"type": "text", "plain_text": text}]


def para(block_id, text, children=False):
    return {"id": block_id, "type": "paragraph", "has_children": children,
            "paragraph": {"rich_text": rich(text)}}


def heading(block_id, level, text):
    kind = f"heading_{level}"
    return {"id": block_id, "type": kind, "has_children": False, kind: {"rich_text": rich(text)}}


def toggle(block_id, text, children=True):
    return {"id": block_id, "type": "toggle", "has_children": children, "toggle": {"rich_text": rich(text)}}


def page(page_id, title, *, tags=None, url=PAGE_URL):
    props = {"Name": {"type": "title", "title": rich(title)}}
    if tags is not None:
        props["Tags"] = {"type": "multi_select", "multi_select": [{"name": t} for t in tags]}
    result = {"id": page_id, "properties": props}
    if url is not None:
        result["url"] = url
    return result


def database(pages, has_more=False, next_cursor=None):
    return {"results": pages, "has_more": has_more, "next_cursor": next_cursor}


@pytest.fixture
def settings(tmp_path):
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text("[]", encoding="utf-8")
    return Settings(model="m", base_url="http://localhost:1234/v1", data_dir=tmp_path / "data",
                    fixtures=fixtures)


def sync(settings, fake, env=ENV, sleep=lambda s: None):
    return notion.cmd_sync_notion(settings, env=env, transport=fake, sleep=sleep)


def notes_of(settings):
    return json.loads(settings.notes_path.read_text(encoding="utf-8"))


def test_page_maps_title_tags_text_and_transcript(settings, capsys):
    fake = FakeNotion(
        databases={"": database([page("p1", "Sourdough starter", tags=["Cooking", "bread"])])},
        children={("p1", ""): {"has_more": False, "results": [
            para("b1", "Feed it twice a day."),
            heading("h1", 2, "Notes"),
            {"id": "b2", "type": "bulleted_list_item", "has_children": False,
             "bulleted_list_item": {"rich_text": rich("Use rye.")}},
            heading("h2", 1, "Transcript"),
            para("t1", "First transcript line."),
            toggle("tg1", "Transcript", children=True),
            heading("h3", 1, "After"),
            para("a1", "Back in the text."),
        ]}, ("tg1", ""): {"has_more": False, "results": [para("t2", "Toggle transcript line.")]}},
    )
    assert sync(settings, fake) == 0
    [note] = notes_of(settings)
    assert note["title"] == "Sourdough starter"
    assert note["tags"] == ["notion", "Cooking", "bread"]
    assert note["text"] == (
        f"Source: {PAGE_URL}\n\nFeed it twice a day.\nNotes\nUse rye.\nAfter\nBack in the text.")
    assert note["transcript"] == "First transcript line.\nToggle transcript line."
    assert note["text"].split("\n", 1)[0] == f"Source: {PAGE_URL}"
    assert "Synced 1 pages from Notion" in capsys.readouterr().out


def test_pagination_of_database_and_block_children(settings):
    fake = FakeNotion(
        databases={
            "": database([page("p1", "One")], has_more=True, next_cursor="c1"),
            "c1": database([page("p2", "Two", url=PAGE_URL.replace("1" * 32, "2" * 32))]),
        },
        children={
            ("p1", ""): {"has_more": True, "next_cursor": "k1", "results": [para("b1", "First page of blocks.")]},
            ("p1", "k1"): {"has_more": False, "results": [para("b2", "Second page of blocks.")]},
        },
    )
    assert sync(settings, fake) == 0
    titles = [n["title"] for n in notes_of(settings)]
    assert titles == ["One", "Two"]
    assert notes_of(settings)[0]["text"].endswith("First page of blocks.\nSecond page of blocks.")
    queries = [r for r in fake.requests if r[0] == "POST"]
    assert [q[3].get("start_cursor") for q in queries] == [None, "c1"]


def test_resync_replaces_note_and_keeps_local_tags(settings):
    fake = FakeNotion(
        databases={"": database([page("p1", "Old title", tags=["cooking"])])},
        children={("p1", ""): {"has_more": False, "results": [para("b1", "Old text.")]}},
    )
    sync(settings, fake)
    [note] = notes_of(settings)
    tools.update_note_tags(settings.notes_path, note["id"], ["mine"])

    fake.databases[""] = database([page("p1", "New title", tags=["cooking"])])
    fake.children[("p1", "")] = {"has_more": False, "results": [para("b1", "New text.")]}
    assert sync(settings, fake) == 0

    notes = notes_of(settings)
    assert len(notes) == 1
    assert notes[0]["id"] == note["id"]
    assert notes[0]["title"] == "New title"
    assert notes[0]["text"].endswith("New text.")
    assert notes[0]["tags"] == ["mine"]


def test_429_is_retried_after_retry_after(settings):
    fake = FakeNotion(databases={"": database([page("p1", "One")])},
                      children={("p1", ""): {"has_more": False, "results": []}})
    fake.queue = [(429, {"Retry-After": "2"}, {}), (429, {"retry-after": "x"}, {})]
    waits = []
    assert sync(settings, fake, sleep=waits.append) == 0
    assert waits == [2.0, 1.0]
    assert len(notes_of(settings)) == 1


def test_429_gives_up_after_a_few_tries(settings, capsys):
    fake = FakeNotion()
    fake.queue = [(429, {"Retry-After": "0"}, {})] * 10
    waits = []
    assert sync(settings, fake, sleep=waits.append) == 1
    assert len(waits) == notion.MAX_RETRIES
    assert "rate limit" in capsys.readouterr().err


def test_nested_children_depth_is_bounded(settings):
    children = {}
    parent = "p1"
    for depth in range(20):  # every block says it has children
        child = f"deep{depth}"
        children[(parent, "")] = {"has_more": False, "results": [para(child, f"level {depth}", children=True)]}
        parent = child
    fake = FakeNotion(databases={"": database([page("p1", "Deep")])}, children=children)
    assert sync(settings, fake) == 0
    reads = [r for r in fake.requests if r[0] == "GET"]
    assert len(reads) <= notion.MAX_DEPTH + 1


def test_page_without_link_is_skipped_and_counted(settings, capsys):
    fake = FakeNotion(databases={"": database([page("p1", "No link", url=None), page("p2", "Linked")])},
                      children={("p2", ""): {"has_more": False, "results": []}})
    assert sync(settings, fake) == 0
    assert [n["title"] for n in notes_of(settings)] == ["Linked"]
    assert "Skipped 1" in capsys.readouterr().out


def test_missing_settings_print_names_only_and_exit_1(settings, capsys):
    fake = FakeNotion()
    assert sync(settings, fake, env={}) == 1
    assert sync(settings, fake, env={"NOTION_TOKEN": TOKEN}) == 1
    err = capsys.readouterr().err
    assert "NOTION_DATABASE_ID" in err and ".env.example" in err
    assert TOKEN not in err and DB_ID not in err
    assert fake.requests == []


def test_bad_database_id_is_not_echoed(settings, capsys):
    env = {"NOTION_TOKEN": TOKEN, "NOTION_DATABASE_ID": "not-an-id-value"}
    assert sync(settings, FakeNotion(), env=env) == 1
    err = capsys.readouterr().err
    assert "not-an-id-value" not in err and TOKEN not in err


def test_secrets_absent_from_output_audit_notes_and_errors(settings, capsys):
    # An HTTP error: the reply itself mentions the database ID and token.
    fake = FakeNotion()
    fake.queue = [(500, {}, {"message": f"bad {DB_ID} {TOKEN}"})]
    assert sync(settings, fake) == 1
    # An unexpected exception whose text contains the URL.
    def boom(method, url, headers, body):
        raise RuntimeError(f"failed at {url}")
    assert notion.cmd_sync_notion(settings, env=ENV, transport=boom, sleep=lambda s: None) == 1
    # A good run after both failures.
    fake = FakeNotion(databases={"": database([page("p1", "Clean")])},
                      children={("p1", ""): {"has_more": False, "results": [para("b1", "Fine.")]}})
    assert sync(settings, fake) == 0

    captured = capsys.readouterr()
    combined = captured.out + captured.err
    audit_text = settings.audit_path.read_text(encoding="utf-8")
    notes_text = settings.notes_path.read_text(encoding="utf-8")
    for secret in (TOKEN, DB_ID):
        assert secret not in combined
        assert secret not in audit_text
        assert secret not in notes_text
    assert "[REDACTED]" in audit_text and "notion_sync" in audit_text


def test_only_read_requests_exist_in_code():
    source = open(notion.__file__, encoding="utf-8").read()
    methods = {m for m in ("GET", "POST", "PUT", "PATCH", "DELETE") if f'"{m}"' in source}
    assert methods == {"GET", "POST"}


def test_notion_source_is_shown_in_web_ui():
    assert web._source_of({"tags": ["notion", "cooking"]}) == "notion"


def test_audit_event_records_counts_only(settings):
    fake = FakeNotion(databases={"": database([page("p1", "One")])},
                      children={("p1", ""): {"has_more": False, "results": []}})
    sync(settings, fake)
    events = [json.loads(line) for line in settings.audit_path.read_text(encoding="utf-8").splitlines()]
    done = next(e for e in events if e["event"] == "notion_sync")
    assert done["pages"] == 1 and done["skipped"] == 0
