"""security/redaction.py

Deterministic Secret Detection & Redaction Filter.

Runs *before* data is persisted to logs, episodic memory, conversation
transcripts, knowledge graph properties, task history, or backups.
Preserves diagnostic structure by replacing only the secret value with
a typed placeholder such as ``[REDACTED_API_KEY]``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RedactionResult:
    """Result of redacting a text string without retaining original secrets."""
    text: str
    redaction_count: int = 0
    categories: tuple[str, ...] = field(default_factory=tuple)


# Ordered from most-specific multi-line blocks to generic key=value pairs.
_BLOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN\s+(?:[A-Z0-9\s]+)?PRIVATE KEY-----"
            r"[\s\S]*?"
            r"-----END\s+(?:[A-Z0-9\s]+)?PRIVATE KEY-----",
            re.MULTILINE,
        ),
    ),
)

_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("DB_CREDENTIAL", re.compile(r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|amqp)://[^:\s/@]+:[^@\s]+@[^\s\"'`]+", re.I)),
    ("AWS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("HF_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("API_KEY", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("JWT_TOKEN", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    (
        "AUTH_HEADER",
        re.compile(
            r"(?i)\b(Authorization\s*:\s*(?:Bearer|Basic|Token)\s+)([^\s,;\"']+)"
        ),
    ),
    (
        "COOKIE",
        re.compile(
            r"(?i)\b((?:Set-)?Cookie\s*:\s*)([^\r\n]+)"
        ),
    ),
)

# Key=value or JSON "key": "value" patterns for sensitive field names.
_KV_SECRET_RE = re.compile(
    r"""(?ix)
    (
        ["']?
        (?:
            api[_-]?key | secret[_-]?key | access[_-]?token | refresh[_-]?token |
            auth[_-]?token | bearer[_-]?token | client[_-]?secret | private[_-]?key |
            db[_-]?pass(?:word)? | password | passwd | secret | session[_-]?id |
            cookie | csrf[_-]?token | signing[_-]?key | encryption[_-]?key
        )
        ["']?
        \s*[:=]\s*
        ["']?
    )
    ([^\s,;'"}\]\r\n]{6,})
    (["']?)
    """
)

# Avoid redacting already-redacted placeholders or obvious dummy values.
_SAFE_PLACEHOLDERS = frozenset({
    "none", "null", "true", "false", "changeme", "example", "placeholder",
    "your_api_key_here", "<redacted>", "redacted",
})


def redact_text(text: str) -> RedactionResult:
    """Deterministically redact secrets from ``text``."""
    if not text or not isinstance(text, str):
        return RedactionResult(text=text if isinstance(text, str) else "", redaction_count=0)

    out = text
    count = 0
    cats: list[str] = []

    def _track(category: str) -> None:
        nonlocal count
        count += 1
        if category not in cats:
            cats.append(category)

    for category, pat in _BLOCK_PATTERNS:
        def _sub_block(m: re.Match[str], cat: str = category) -> str:
            _track(cat)
            return f"[REDACTED_{cat}]"
        out = pat.sub(_sub_block, out)

    for category, pat in _TOKEN_PATTERNS:
        def _sub_token(m: re.Match[str], cat: str = category) -> str:
            _track(cat)
            if m.lastindex and m.lastindex >= 2:
                return f"{m.group(1)}[REDACTED_{cat}]"
            return f"[REDACTED_{cat}]"
        out = pat.sub(_sub_token, out)

    def _sub_kv(m: re.Match[str]) -> str:
        prefix, val, suffix = m.group(1), m.group(2), m.group(3)
        if val.startswith("[REDACTED_") or val.lower() in _SAFE_PLACEHOLDERS:
            return m.group(0)
        _track("ENV_SECRET")
        return f"{prefix}[REDACTED_ENV_SECRET]{suffix}"

    out = _KV_SECRET_RE.sub(_sub_kv, out)
    return RedactionResult(text=out, redaction_count=count, categories=tuple(cats))


def redact_structure(obj: Any) -> Any:
    """Recursively redact secrets inside strings, dicts, lists, and tuples."""
    if isinstance(obj, str):
        return redact_text(obj).text
    if isinstance(obj, dict):
        return {k: redact_structure(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_structure(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(redact_structure(item) for item in obj)
    return obj
