"""Prepare natural, butler-grade spoken text from SAM's chat replies."""
from __future__ import annotations

import re


def _strip_markdown_for_speech(text: str) -> str:
    """Remove markdown syntax so TTS never reads '#', '*', or backticks aloud."""
    # Strip trailing "Model used: ..." metadata footer
    clean = re.sub(r"\n*Model used:.*$", "", text, flags=re.S | re.I)
    # Remove fenced code blocks
    clean = re.sub(r"```[\s\S]*?```", " ", clean)
    # Convert markdown links [label](url) -> label
    clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
    # Remove heading markers (#, ##, ###, ...)
    clean = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", clean)
    # Remove blockquote markers
    clean = re.sub(r"(?m)^\s*>\s?", "", clean)
    # Remove horizontal rules
    clean = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", "", clean)
    # Remove list bullet markers (- , * , + )
    clean = re.sub(r"(?m)^\s*[-*+]\s+", "", clean)
    # Remove bold/italic/strikethrough/inline-code markers
    clean = re.sub(r"(\*\*|__|\*|_|~~|`)", "", clean)
    # Strip emojis, pictographs, dingbats, variation selectors, and ZWJ so TTS never reads them aloud
    clean = re.sub(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\uFE00-\uFE0F\u200D]+", "", clean)
    # Collapse excessive whitespace/newlines into natural pauses
    clean = re.sub(r"\n{2,}", ". ", clean)
    clean = re.sub(r"\n", ", ", clean)
    clean = re.sub(r"\s{2,}", " ", clean)
    clean = re.sub(r"\.\s*\.", ".", clean)
    return clean.strip()


def _normalize_for_speech(text: str) -> str:
    """Normalize technical symbols, URLs, and abbreviations for natural TTS pronunciation."""
    out = text
    # Replace full URLs with domain/friendly phrasing
    out = re.sub(r"https?://127\.0\.0\.1(?::\d+)?\S*", "localhost", out)
    out = re.sub(r"https?://([^\s/]+)\S*", r"\1", out)
    # Replace Windows/Unix file paths with just the filename
    out = re.sub(r"[A-Za-z]:\\(?:[^\\\s]+\\)+([^\\\s]+)", r"\1", out)
    # Pronunciation-friendly technical terms
    replacements = (
        (r"\bVRAM\b", "V-RAM"),
        (r"\bDPAPI\b", "D-P-A-P-I"),
        (r"\bOAuth2\b", "OAuth 2"),
        (r"\bJSON\b", "Jason"),
        (r"\bSQLite\b", "sequel-lite"),
        (r"\bTTS\b", "text-to-speech"),
        (r"\bSTT\b", "speech-to-text"),
        (r"(\d+(?:\.\d+)?)%", r"\1 percent"),
    )
    for pattern, repl in replacements:
        out = re.sub(pattern, repl, out)
    return out


def spoken_sentences(text: str, *, max_sentences: int = 10) -> list[str]:
    """Split a reply into clean, speakable sentences for responsive TTS playback."""
    clean = _normalize_for_speech(_strip_markdown_for_speech(text))
    if not clean:
        return []
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    return parts[:max_sentences]


def spoken_reply(text: str) -> str:
    """Return natural, expressive speech text without raw markdown or code dumps."""
    if not text:
        return ""
    import os
    try:
        max_chars = max(300, int(os.environ.get("SAM_SPOKEN_MAX_CHARS", "1200")))
    except ValueError:
        max_chars = 1200
    has_code = bool(re.search(r"```[\s\S]*?```", text))
    clean = _normalize_for_speech(_strip_markdown_for_speech(text))
    if has_code:
        snippet = clean[:320].rsplit(" ", 1)[0] if len(clean) > 320 else clean
        prefix = f"{snippet}. " if snippet else ""
        return prefix + "I put the code right in the chat for you to check out!"
    if len(clean) > max_chars:
        sentences = re.split(r"(?<=[.!?])\s+", clean)
        spoken = ""
        target = max_chars - 100
        for s in sentences:
            if len(spoken) + len(s) + 1 > target and spoken:
                break
            spoken = f"{spoken} {s}".strip()
        if not spoken:
            spoken = clean[:target].rsplit(" ", 1)[0] + "."
        return f"{spoken} I left the rest of the details in the chat for you."
    return clean
