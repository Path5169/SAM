"""Boundary Diagnostics: read-only aggregation of Security module state for
observability.

It enforces nothing: it only reports, so the Security module remains
understandable and debuggable from the outside.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from security.access_control import AccessControlEngine
from security.boundary import BoundaryManager
from security.exposure import ExposureManager
from security.models import AccessDecision, BoundaryEvent, BoundaryViolation, TrustRecord
from security.trust import TrustEvaluationLayer


@dataclass(slots=True)
class DiagnosticsReport:
    boundary_integrity: float
    boundary_violation_count: int
    recent_events: list[BoundaryEvent]
    recent_violations: list[BoundaryViolation]
    access_history: list[AccessDecision]
    public_surface: list[str]
    trust_records: list[TrustRecord]
    generated_at: float = field(default_factory=time.time)


class BoundaryDiagnostics:
    def __init__(
        self,
        boundary: BoundaryManager,
        access_control: AccessControlEngine,
        exposure: ExposureManager,
        trust: TrustEvaluationLayer,
    ) -> None:
        self._boundary = boundary
        self._access_control = access_control
        self._exposure = exposure
        self._trust = trust

    def generate_report(self, history_limit: int = 50) -> DiagnosticsReport:
        health = self._boundary.surface_integrity_check()
        return DiagnosticsReport(
            boundary_integrity=health.integrity_score,
            boundary_violation_count=health.violation_count,
            recent_events=self._boundary.recent_events(history_limit),
            recent_violations=self._boundary.recent_violations(history_limit),
            access_history=self._access_control.all_history(history_limit),
            public_surface=self._exposure.public_surface(),
            trust_records=self._trust.all_records(),
        )

    def protection_metrics(self) -> dict[str, float | int]:
        health = self._boundary.surface_integrity_check()
        history = self._access_control.all_history(limit=10_000)
        denied = sum(1 for d in history if not d.approved)
        total = len(history)
        return {
            "integrity_score": health.integrity_score,
            "total_violations": health.violation_count,
            "total_interactions": total,
            "denied_interactions": denied,
            "approval_rate": (total - denied) / total if total else 1.0,
        }
