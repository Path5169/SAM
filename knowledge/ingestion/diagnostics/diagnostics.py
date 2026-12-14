"""Read-only reporting surface over digestion activity.

Diagnostics observes other components; it never mutates digestion state.
"""
from dataclasses import dataclass
from ..waste.waste_management import WasteBin, WasteRecord


@dataclass(frozen=True)
class IntakeRecord:
    identifier: str
    domain: str
    tick: int
    outcome: str  # "digested", "rejected"


@dataclass(frozen=True)
class DiagnosticsReport:
    total_intake_observed: int
    total_chunks_produced: int
    total_nutrient_units_extracted: int
    waste_counts_by_reason: dict[str, int]
    recent_intake: list[IntakeRecord]
    recent_waste: list[WasteRecord]
    recent_failures: list[str]


class DigestionDiagnostics:
    def __init__(self, waste_bin: WasteBin, history_limit: int = 200):
        self._waste_bin = waste_bin
        self._history_limit = history_limit
        self._intake_history: list[IntakeRecord] = []
        self._failure_history: list[str] = []
        self._total_chunks = 0
        self._total_nutrient_units = 0

    def record_intake(self, identifier: str, domain: str, tick: int, outcome: str) -> None:
        self._intake_history.append(IntakeRecord(identifier, domain, tick, outcome))
        if len(self._intake_history) > self._history_limit:
            self._intake_history.pop(0)

    def record_failure(self, description: str) -> None:
        self._failure_history.append(description)
        if len(self._failure_history) > self._history_limit:
            self._failure_history.pop(0)

    def record_output(self, chunk_count: int, nutrient_unit_count: int) -> None:
        self._total_chunks += chunk_count
        self._total_nutrient_units += nutrient_unit_count

    def report(self, recent: int = 10) -> DiagnosticsReport:
        return DiagnosticsReport(
            total_intake_observed=len(self._intake_history),
            total_chunks_produced=self._total_chunks,
            total_nutrient_units_extracted=self._total_nutrient_units,
            waste_counts_by_reason=self._waste_bin.count_by_reason(),
            recent_intake=self._intake_history[-recent:],
            recent_waste=self._waste_bin.records()[-recent:],
            recent_failures=self._failure_history[-recent:],
        )
