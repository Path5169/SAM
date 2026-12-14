"""Severity Assessment Engine.

Determines how intense a pain signal is, taking into account both the signal's
own raw intensity and the recent history of the condition it belongs to.
Severity influences priority; it does not dictate behavior.
"""

from __future__ import annotations

from .models import PainAssessment, PainOccurrence, PainSignal
from .types import Severity

# (score_floor, severity) pairs, ascending. A score qualifies for the highest
# tier whose floor it meets or exceeds.
_SEVERITY_THRESHOLDS: list[tuple[float, Severity]] = [
    (0.0, Severity.NONE),
    (0.05, Severity.NOTICE),
    (0.25, Severity.MILD),
    (0.5, Severity.MODERATE),
    (0.75, Severity.SEVERE),
    (0.9, Severity.CRITICAL),
]

_MAX_HISTORY_WINDOW = 5
_HISTORY_FACTOR_PER_OCCURRENCE = 0.08
_HISTORY_FACTOR_CAP = 0.5
_UNQUANTIFIED_CONFIDENCE_BASE = 0.5
_QUANTIFIED_CONFIDENCE_BASE = 0.85
_CORROBORATION_PER_OCCURRENCE = 0.03
_CORROBORATION_CAP = 0.15


class SeverityAssessmentEngine:
    """Maps signal intensity plus recent history onto a Severity classification."""

    def assess(self, signal: PainSignal, prior_occurrences: list[PainOccurrence]) -> PainAssessment:
        history_factor = self._history_factor(prior_occurrences)
        score = max(0.0, min(1.0, signal.raw_intensity * (1.0 + history_factor)))
        severity = self._score_to_severity(score)
        confidence = self._estimate_confidence(signal, prior_occurrences)
        return PainAssessment(severity=severity, confidence=confidence, score=score)

    @staticmethod
    def _history_factor(prior_occurrences: list[PainOccurrence]) -> float:
        if not prior_occurrences:
            return 0.0
        recent = prior_occurrences[-_MAX_HISTORY_WINDOW:]
        return min(_HISTORY_FACTOR_CAP, _HISTORY_FACTOR_PER_OCCURRENCE * len(recent))

    @staticmethod
    def _estimate_confidence(signal: PainSignal, prior_occurrences: list[PainOccurrence]) -> float:
        base = _UNQUANTIFIED_CONFIDENCE_BASE if signal.evidence.raw_metric is None else _QUANTIFIED_CONFIDENCE_BASE
        corroboration = min(_CORROBORATION_CAP, _CORROBORATION_PER_OCCURRENCE * len(prior_occurrences))
        return min(1.0, base + corroboration)

    @staticmethod
    def _score_to_severity(score: float) -> Severity:
        severity = Severity.NONE
        for floor, level in _SEVERITY_THRESHOLDS:
            if score >= floor:
                severity = level
        return severity
