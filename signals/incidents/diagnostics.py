"""Pain Diagnostics.

Read-only visibility into application distress: severity trends, escalation traces,
recovery timelines, persistence statistics, and category breakdowns. Diagnostics
never alters pain state -- it only observes and reports, so that pain behavior
stays understandable and debuggable.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from .escalation.records import EscalationRecord
from .models import PainState
from .types import PainCategory, Severity


@dataclass(frozen=True)
class _PainHistoryEntry:
    recorded_at: datetime
    severity: Severity
    status: str


class PainDiagnostics:
    def __init__(self):
        self._history: dict[str, list[_PainHistoryEntry]] = {}
        self._escalations: dict[str, list[EscalationRecord]] = {}
        self._resolutions: dict[str, datetime] = {}

    def record_state(self, state: PainState) -> None:
        entry = _PainHistoryEntry(
            recorded_at=datetime.now(timezone.utc),
            severity=state.severity,
            status=state.status.value,
        )
        self._history.setdefault(state.pain_id, []).append(entry)
        if state.resolved_at is not None:
            self._resolutions[state.pain_id] = state.resolved_at

    def record_escalation(self, record: EscalationRecord) -> None:
        self._escalations.setdefault(record.pain_id, []).append(record)

    def severity_trend(self, pain_id: str) -> list[tuple[datetime, Severity]]:
        return [(e.recorded_at, e.severity) for e in self._history.get(pain_id, [])]

    def escalation_trace(self, pain_id: str) -> list[EscalationRecord]:
        return list(self._escalations.get(pain_id, []))

    def recovery_timeline(self, pain_id: str) -> Optional[datetime]:
        return self._resolutions.get(pain_id)

    def persistence_statistics(self) -> dict[str, int]:
        """Number of recorded observations per pain_id, a proxy for how persistent
        each condition has been."""
        return {pain_id: len(entries) for pain_id, entries in self._history.items()}

    def category_report(self, states: list[PainState]) -> dict[PainCategory, int]:
        report: dict[PainCategory, int] = {}
        for state in states:
            report[state.category] = report.get(state.category, 0) + 1
        return report

    def export_summary(self) -> dict[str, object]:
        return {
            "tracked_pain_ids": list(self._history.keys()),
            "resolved_count": len(self._resolutions),
            "escalation_count": sum(len(v) for v in self._escalations.values()),
        }
