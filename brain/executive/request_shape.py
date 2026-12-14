"""Request shape classification for multi-step vs single-turn prompts."""
from __future__ import annotations

import re

_MULTI_STEP_RE = re.compile(
    r"\b(?:and\s+then|then\s+after|step\s+by\s+step|first\b.*\bthen\b|1\.\s+.*2\.\s+)\b",
    re.IGNORECASE | re.DOTALL,
)


def is_multi_step_request(text: str) -> bool:
    """Return True when a user prompt explicitly describes multiple sequential steps."""
    if not text or not text.strip():
        return False
    return bool(_MULTI_STEP_RE.search(text.strip()))
