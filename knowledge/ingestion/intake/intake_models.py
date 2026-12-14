"""Canonical intake envelope used by every domain.

Whatever the source, by the time material reaches the rest of the pipeline
it has been normalized into a RawIntake. The Parsing Engine never branches
on domain-specific raw types -- only on content_format.
"""
from dataclasses import dataclass, field
from enum import Enum


class IntakeDomain(Enum):
    DOCUMENT = "document"
    KNOWLEDGE_ARCHIVE = "knowledge_archive"
    CODE = "code"
    CONVERSATION = "conversation"
    EXPERIENCE_STREAM = "experience_stream"


@dataclass(frozen=True)
class RawIntake:
    """A single unit of incoming material, already normalized to a common
    envelope. content is always text -- binary formats (e.g. PDF, DOCX) are
    expected to be converted to text by their own intake adapter before
    reaching this point; that conversion is out of scope for this package.
    """

    domain: IntakeDomain
    identifier: str
    content: str
    content_format: str  # e.g. "text/plain", "text/markdown", "text/code", "text/records"
    source_metadata: dict = field(default_factory=dict)
    received_at_tick: int = 0
