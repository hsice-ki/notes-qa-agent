"""Remove emails, phone numbers and API keys from text before a model or log sees them."""

import re

_API_KEY = [
    r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}",  # OpenAI
    r"\bgithub_pat_[A-Za-z0-9_]{20,}",  # GitHub fine-grained token
    r"\bgh[pousr]_[A-Za-z0-9]{20,}",  # GitHub classic tokens
    r"\bntn_[A-Za-z0-9]{20,}",  # Notion
    r"\bsecret_[A-Za-z0-9]{20,}",  # Notion integration secret
    r"\bAKIA[0-9A-Z]{16}\b",  # AWS access key id
    r"\bAIza[0-9A-Za-z_\-]{35}",  # Google API key
    r"\bxox[bap]-[A-Za-z0-9\-]{10,}",  # Slack
]

# Phone rules run after keys. Plain 3-3-4 digit groups are not matched
# inside dates (2026-12-02), versions (3.11.9) or years, because each
# group needs its exact digit count and a non-digit boundary.
_RULES = [
    *((re.compile(p), "[API_KEY]") for p in _API_KEY),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/\-]+=*"), "Bearer [API_KEY]"),
    (re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    (re.compile(r"\+\d{1,3}(?:[ .\-]?\(?\d{1,4}\)?){2,5}"), "[PHONE]"),
    (re.compile(r"(?<!\d)(?:\(\d{3}\)\s?|\d{3}[ .\-])\d{3}[ .\-]\d{4}(?!\d)"), "[PHONE]"),
]


def redact(text: str) -> str:
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    return text
