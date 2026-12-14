"""Persistence Tracker.

Watches how long a PainState has remained unresolved and how often it recurs,
so that chronic, low-grade distress cannot be silently ignored forever even if
no single occurrence is severe enough to demand attention on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from .models import PainState
from .types import Severity

_DEFAULT_CHRONIC_DURATION = timedelta(minutes=10)
_DEFAULT_CHRONIC_OCCURRENCE_THRESHOLD = 5


@dataclass(frozen=True)
class PersistenceVerdict:
    """Result of evaluating a PainState's persistence at a point in time."""

    is_chronic: bool
    duration: timedelta
    should_escalate_severity: bool
    escalated_severity: Severity


class PersistenceTracker:
    """Classifies a PainState as chronic once it outlasts a duration or recurrence
    threshold, and recommends a one-level severity escalation when that happens.

    The tracker only ever recommends; PainCore decides whether to apply the
    recommendation.
    """

    def __init__(
        self,
        chronic_duration: timedelta = _DEFAULT_CHRONIC_DURATION,
        chronic_occurrence_threshold: int = _DEFAULT_CHRONIC_OCCURRENCE_THRESHOLD,
    ):
        self._chronic_duration = chronic_duration
        self._chronic_occurrence_threshold = chronic_occurrence_threshold

    def evaluate(self, state: PainState, now: datetime) -> PersistenceVerdict:
        duration = now - state.first_observed
        is_chronic = (
            duration >= self._chronic_duration
            or state.occurrence_count >= self._chronic_occurrence_threshold
        )

        escalated_severity = state.severity
        should_escalate = False
        if is_chronic and state.severity < Severity.CRITICAL:
            escalated_severity = Severity(int(state.severity) + 1)
            should_escalate = True

        return PersistenceVerdict(
            is_chronic=is_chronic,
            duration=duration,
            should_escalate_severity=should_escalate,
            escalated_severity=escalated_severity,
        )
