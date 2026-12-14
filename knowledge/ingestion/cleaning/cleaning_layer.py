"""Prepares parsed segments for transformation: removes corruption,
duplicates, and irrelevant artifacts. Cleaning improves quality; it never
judges truth or meaning.
"""
import re
from dataclasses import dataclass
from ..parsing.parsing_engine import ParsedDocument, Segment

_CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_INLINE_WHITESPACE_PATTERN = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class CleaningReport:
    segments_in: int
    segments_out: int
    removed_empty: int
    removed_duplicate: int
    control_chars_stripped: int


@dataclass(frozen=True)
class CleanedDocument:
    intake_identifier: str
    content_format: str
    segments: list[Segment]
    report: CleaningReport


class CleaningLayer:
    def clean(self, parsed: ParsedDocument) -> CleanedDocument:
        seen: set[str] = set()
        cleaned_segments: list[Segment] = []
        removed_empty = 0
        removed_duplicate = 0
        control_chars_stripped = 0

        preserve_whitespace = parsed.content_format == "text/code"

        for segment in parsed.segments:
            text, stripped_count = self._strip_control_chars(segment.content)
            control_chars_stripped += stripped_count
            text = text.strip("\n") if preserve_whitespace else _INLINE_WHITESPACE_PATTERN.sub(" ", text).strip()

            if not text.strip():
                removed_empty += 1
                continue

            if text in seen:
                removed_duplicate += 1
                continue
            seen.add(text)

            cleaned_segments.append(Segment(
                segment_id=segment.segment_id,
                order=segment.order,
                content=text,
                segment_type=segment.segment_type,
                metadata=segment.metadata,
            ))

        report = CleaningReport(
            segments_in=len(parsed.segments),
            segments_out=len(cleaned_segments),
            removed_empty=removed_empty,
            removed_duplicate=removed_duplicate,
            control_chars_stripped=control_chars_stripped,
        )
        return CleanedDocument(
            intake_identifier=parsed.intake_identifier,
            content_format=parsed.content_format,
            segments=cleaned_segments,
            report=report,
        )

    @staticmethod
    def _strip_control_chars(text: str) -> tuple[str, int]:
        matches = _CONTROL_CHAR_PATTERN.findall(text)
        if not matches:
            return text, 0
        return _CONTROL_CHAR_PATTERN.sub("", text), len(matches)
