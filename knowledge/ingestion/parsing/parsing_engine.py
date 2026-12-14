"""Breaks raw intake content into structural segments.

The Parsing Engine decomposes; it never interprets what a segment means.
Segmentation strategy is chosen by content_format, not by domain -- a
markdown knowledge-archive excerpt and a markdown document segment the
same way.
"""
import re
from dataclasses import dataclass, field
from typing import Callable

_TOKEN_PATTERN = re.compile(r"\S+")
_MARKDOWN_HEADER_PATTERN = re.compile(r"^(#{1,6})\s+(.*)$")
_DEFINITION_LIKE_LINE_PATTERN = re.compile(r"^\s*(def|class|function|fn|public|private)\s", re.MULTILINE)


@dataclass(frozen=True)
class Segment:
    segment_id: str
    order: int
    content: str
    segment_type: str  # "paragraph", "section", "record"
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ParsedDocument:
    intake_identifier: str
    content_format: str
    segments: list[Segment]
    token_count: int


def _split_plain_text(content: str) -> list[tuple[str, dict]]:
    blocks = re.split(r"\n\s*\n", content.strip())
    return [(b.strip(), {}) for b in blocks if b.strip()]


def _split_markdown(content: str) -> list[tuple[str, dict]]:
    lines = content.splitlines()
    sections: list[tuple[str, dict]] = []
    current_lines: list[str] = []
    current_meta: dict = {}

    def flush() -> None:
        text = "\n".join(current_lines).strip()
        if text:
            sections.append((text, dict(current_meta)))

    for line in lines:
        match = _MARKDOWN_HEADER_PATTERN.match(line)
        if match:
            flush()
            current_lines = []
            current_meta = {"header_level": len(match.group(1)), "header_title": match.group(2).strip()}
        else:
            current_lines.append(line)
    flush()
    return sections if sections else _split_plain_text(content)


def _split_code(content: str) -> list[tuple[str, dict]]:
    blocks = re.split(r"\n\s*\n", content.strip())
    result = []
    for block in blocks:
        if not block.strip():
            continue
        is_definition = bool(_DEFINITION_LIKE_LINE_PATTERN.search(block))
        result.append((block.strip(), {"looks_like_definition": is_definition}))
    return result


def _split_records(content: str) -> list[tuple[str, dict]]:
    lines = [line for line in content.splitlines() if line.strip()]
    return [(line, {}) for line in lines]


# The single place that maps a content_format to a segmentation strategy.
# Extend this table for new formats; do not branch on format elsewhere.
_SEGMENTATION_STRATEGIES: dict[str, Callable[[str], list[tuple[str, dict]]]] = {
    "text/plain": _split_plain_text,
    "text/markdown": _split_markdown,
    "text/code": _split_code,
    "text/records": _split_records,
}


class ParsingEngine:
    def parse(self, intake_identifier: str, content: str, content_format: str) -> ParsedDocument:
        strategy = _SEGMENTATION_STRATEGIES.get(content_format, _split_plain_text)
        raw_segments = strategy(content)

        segments = []
        for i, (text, meta) in enumerate(raw_segments):
            if "header_level" in meta:
                segment_type = "section"
            elif content_format == "text/records":
                segment_type = "record"
            else:
                segment_type = "paragraph"
            segments.append(Segment(
                segment_id=f"{intake_identifier}:seg{i}",
                order=i,
                content=text,
                segment_type=segment_type,
                metadata=meta,
            ))

        token_count = len(_TOKEN_PATTERN.findall(content))
        return ParsedDocument(
            intake_identifier=intake_identifier,
            content_format=content_format,
            segments=segments,
            token_count=token_count,
        )
