"""Adapters convert domain-specific raw material into a RawIntake.

New intake sources (PDF, Word, Wikipedia dumps, source repositories,
dialogue transcripts, sensory streams) are added by registering a new
adapter -- never by changing the Parsing Engine or anything downstream.
"""
from typing import Protocol
from .intake_models import RawIntake, IntakeDomain


class IntakeAdapter(Protocol):
    """Implemented per intake source. Anything that can produce a
    RawIntake can be registered; the Ingestion places no constraint
    on how the adapter itself acquires its raw material."""

    def adapt(self, identifier: str, raw: object, current_tick: int) -> RawIntake: ...


class TextIntakeAdapter:
    """Generic adapter for any domain whose raw material is already plain
    or lightly-marked-up text (documents, knowledge archive excerpts,
    conversation transcripts). `raw` is expected to be a str."""

    def __init__(self, domain: IntakeDomain, content_format: str = "text/plain"):
        self._domain = domain
        self._content_format = content_format

    def adapt(self, identifier: str, raw: object, current_tick: int) -> RawIntake:
        if not isinstance(raw, str):
            raise TypeError("TextIntakeAdapter expects raw material of type str")
        return RawIntake(
            domain=self._domain,
            identifier=identifier,
            content=raw,
            content_format=self._content_format,
            received_at_tick=current_tick,
        )


class StructuredRecordIntakeAdapter:
    """Generic adapter for raw material arriving as a sequence of
    structured records (dicts) rather than free text -- the expected shape
    for future Experience Stream intake (sensory observations, execution
    histories) once the Sensory and Muscular Systems supply it. The
    Ingestion does not interpret record contents; it only flattens
    them into a textual structure the Parsing Engine can segment."""

    def __init__(self, domain: IntakeDomain = IntakeDomain.EXPERIENCE_STREAM):
        self._domain = domain

    def adapt(self, identifier: str, raw: object, current_tick: int) -> RawIntake:
        if not isinstance(raw, list):
            raise TypeError("StructuredRecordIntakeAdapter expects a list of dict records")
        lines = []
        for i, record in enumerate(raw):
            if not isinstance(record, dict):
                raise TypeError(f"record {i} is not a dict")
            fields = ", ".join(f"{k}={v!r}" for k, v in record.items())
            lines.append(f"record {i}: {fields}")
        return RawIntake(
            domain=self._domain,
            identifier=identifier,
            content="\n".join(lines),
            content_format="text/records",
            source_metadata={"record_count": len(raw)},
            received_at_tick=current_tick,
        )
