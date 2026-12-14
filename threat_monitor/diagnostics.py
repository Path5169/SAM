"""Python port of threat_monitor/diagnostics/Diagnostics.ts."""

from __future__ import annotations

import time

from .risk import max_threat_level
from .types import (
    BaselineDeviation,
    EscalationSignal,
    IntegrityReport,
    QuarantineRecommendation,
    Threat,
    ThreatLevel,
)

_MAX_HISTORY = 500


def _capped(items: list, next_item) -> list:
    return items[-(_MAX_HISTORY - 1):] + [next_item]


class Diagnostics:
    """Maintains the threat monitor's complete audit trail.

    All threat detections, escalations, quarantine recommendations,
    and baseline deviations are recorded here for inspection and
    debugging.

    The Threat Monitor should be fully understandable and auditable.
    """

    def __init__(self) -> None:
        self._threats: list[Threat] = []
        self._escalations: list[EscalationSignal] = []
        self._quarantines: list[QuarantineRecommendation] = []
        self._deviations: list[BaselineDeviation] = []

    def record_threat(self, threat: Threat) -> None:
        self._threats = _capped(self._threats, threat)

    def record_escalation(self, signal: EscalationSignal) -> None:
        self._escalations = _capped(self._escalations, signal)

    def record_quarantine_recommendation(self, rec: QuarantineRecommendation) -> None:
        self._quarantines = _capped(self._quarantines, rec)

    def record_baseline_deviation(self, deviation: BaselineDeviation) -> None:
        self._deviations = _capped(self._deviations, deviation)

    def get_threat_history(self, limit: int = 50) -> list[Threat]:
        return self._threats[-limit:]

    def get_escalation_history(self, limit: int = 50) -> list[EscalationSignal]:
        return self._escalations[-limit:]

    def get_quarantine_history(self, limit: int = 50) -> list[QuarantineRecommendation]:
        return self._quarantines[-limit:]

    def get_baseline_deviations(self, limit: int = 50) -> list[BaselineDeviation]:
        return self._deviations[-limit:]

    def build_integrity_report(self, registered_components: int, unknown_interaction_count: int) -> IntegrityReport:
        recent = self._threats[-20:]
        active = [t for t in recent if t.level != ThreatLevel.NONE]

        return IntegrityReport(
            timestamp=time.time() * 1000.0,
            overall_status=max_threat_level([t.level for t in active]),
            active_threats=active,
            recent_escalations=self._escalations[-10:],
            baseline_deviations=self._deviations[-10:],
            registered_components=registered_components,
            unknown_interaction_count=unknown_interaction_count,
        )

    def statistics(self) -> dict:
        by_level = {level.value: 0 for level in ThreatLevel}
        for t in self._threats:
            by_level[t.level] += 1

        return {
            "totalThreats": len(self._threats),
            "totalEscalations": len(self._escalations),
            "totalQuarantineRecommendations": len(self._quarantines),
            "byLevel": by_level,
        }
