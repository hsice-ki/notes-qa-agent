import pytest

from agent.redact import redact

# Fake keys are built at runtime from two pieces so no key-shaped literal sits in this file.
FAKE_KEYS = [
    ("sk-" + "x" * 24, "OpenAI"),
    ("sk-proj-" + "x" * 24, "OpenAI project"),
    ("ghp_" + "x" * 36, "GitHub personal"),
    ("gho_" + "x" * 36, "GitHub OAuth"),
    ("github_pat_" + "x" * 40, "GitHub fine-grained"),
    ("ntn_" + "x" * 40, "Notion"),
    ("secret_" + "x" * 40, "Notion secret"),
    ("AKIA" + "X" * 16, "AWS"),
    ("AIza" + "x" * 35, "Google"),
    ("xox" + "b-" + "1" * 12 + "-abc", "Slack bot"),
    ("xox" + "a-" + "1" * 12 + "-abc", "Slack app"),
    ("xox" + "p-" + "1" * 12 + "-abc", "Slack user"),
]


@pytest.mark.parametrize("key,_label", FAKE_KEYS, ids=[label for _, label in FAKE_KEYS])
def test_api_key_patterns_are_redacted(key, _label):
    assert redact(f"token is {key} ok") == "token is [API_KEY] ok"


def test_bearer_token_is_redacted():
    assert redact("Authorization: Bearer fake.token-123") == (
        "Authorization: Bearer [API_KEY]"
    )


def test_api_key_inside_identifier_is_not_matched():
    # "task-" and "client_secret_" are not keys: no word boundary before the prefix.
    text = "task-manager and client_secret_handling"
    assert redact(text) == text


@pytest.mark.parametrize(
    "email",
    ["jane.doe@example.com", "fake_user+tag@mail.example.org"],
)
def test_email_is_redacted(email):
    assert redact(f"write to {email} please") == "write to [EMAIL] please"


@pytest.mark.parametrize(
    "phone",
    [
        "(415) 555-0132",
        "415-555-0132",
        "415.555.0132",
        "+1 415 555 0132",
        "+44 20 7946 0958",
    ],
)
def test_phone_is_redacted(phone):
    assert redact(f"call {phone} today") == "call [PHONE] today"


@pytest.mark.parametrize(
    "text",
    [
        "Meeting on 2026-12-02 at 14:30.",
        "Pinned Python 3.11.9 in the lockfile.",
        "The sample costs $42.50 each.",
        "Bake at 180 C for 25 minutes.",
        "Open note-001 first.",
        "Founded in 1999.",
        "Buy 12 apples and 3 pears.",
    ],
)
def test_non_sensitive_text_is_unchanged(text):
    assert redact(text) == text


def test_mixed_text_redacts_only_sensitive_parts():
    key = "sk-" + "x" * 24
    text = f"From jane.doe@example.com on 2026-12-02, key {key}"
    assert redact(text) == "From [EMAIL] on 2026-12-02, key [API_KEY]"
