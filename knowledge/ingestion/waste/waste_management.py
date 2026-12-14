"""Identifies and records information unsuitable for further processing.

Waste management protects downstream systems from contamination; it does
not attempt to recover or reinterpret discarded material.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class WasteRecord:
    intake_identifier: str
    stage: str  # "integrity", "cleaning", "transformation"
    reason: str
    tick: int
    snippet: str = ""


class WasteBin:
    def __init__(self, history_limit: int = 500, snippet_chars: int = 120):
        self._records: list[WasteRecord] = []
        self._history_limit = history_limit
        self._snippet_chars = snippet_chars

    def discard(self, intake_identifier: str, stage: str, reason: str, tick: int, content: str = "") -> None:
        record = WasteRecord(
            intake_identifier=intake_identifier,
            stage=stage,
            reason=reason,
            tick=tick,
            snippet=content[: self._snippet_chars],
        )
        self._records.append(record)
        if len(self._records) > self._history_limit:
            self._records.pop(0)

    def records(self) -> list[WasteRecord]:
        return list(self._records)

    def count_by_reason(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self._records:
            counts[record.reason] = counts.get(record.reason, 0) + 1
        return counts
