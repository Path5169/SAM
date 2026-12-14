"""Boundary Manager: enforces the membrane between the internal application and
the external environment.

It does not decide *who* may pass (Access Control Engine) or *what* may be
seen (Exposure Manager): it enforces that every crossing is validated and
recorded, and tracks the health of the boundary itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from security.exceptions import BoundaryViolationError
from security.models import (
    AccessRequest,
    BoundaryDirection,
    BoundaryEvent,
    BoundaryViolation,
    InteractionOutcome,
)

_EVENT_VIOLATION_PENALTY = 0.01
_SEVERITY_PENALTY_STEP = 0.02


@dataclass(slots=True)
class SurfaceHealth:
    integrity_score: float = 1.0
    violation_count: int = 0
    last_check: float = field(default_factory=time.time)


class BoundaryManager:
    def __init__(self) -> None:
        self._health = SurfaceHealth()
        self._events: list[BoundaryEvent] = []
        self._violations: list[BoundaryViolation] = []

    def validate_entry(self, request: AccessRequest) -> None:
        self._assert_direction(request, BoundaryDirection.INBOUND)

    def validate_exit(self, request: AccessRequest) -> None:
        self._assert_direction(request, BoundaryDirection.OUTBOUND)

    def _assert_direction(self, request: AccessRequest, expected: BoundaryDirection) -> None:
        if request.direction is not expected:
            raise BoundaryViolationError(
                f"request {request.request_id} declared direction "
                f"'{request.direction}' but was routed as '{expected}'"
            )

    def record_event(self, event: BoundaryEvent) -> None:
        self._events.append(event)
        if event.outcome is InteractionOutcome.DENIED:
            self._health.violation_count += 1
            self._health.integrity_score = max(0.0, self._health.integrity_score - _EVENT_VIOLATION_PENALTY)

    def record_violation(self, violation: BoundaryViolation) -> None:
        self._violations.append(violation)
        self._health.integrity_score = max(
            0.0, self._health.integrity_score - violation.severity * _SEVERITY_PENALTY_STEP
        )

    def surface_integrity_check(self) -> SurfaceHealth:
        self._health.last_check = time.time()
        return self._health

    def recent_events(self, limit: int = 50) -> list[BoundaryEvent]:
        return self._events[-limit:]

    def recent_violations(self, limit: int = 50) -> list[BoundaryViolation]:
        return self._violations[-limit:]
