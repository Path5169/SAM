"""Python port of threat_monitor/risk/{RiskClassifier,RiskAssessmentLayer}.ts."""

from __future__ import annotations

from .types import Threat, ThreatLevel

_LEVEL_ORDER: dict[str, int] = {
    ThreatLevel.NONE: 0,
    ThreatLevel.LOW: 1,
    ThreatLevel.MODERATE: 2,
    ThreatLevel.HIGH: 3,
    ThreatLevel.CRITICAL: 4,
}


def classify_score(raw_score: float) -> str:
    """Maps a raw detector score [0, 1] to a ThreatLevel.

    Thresholds are chosen to produce a graduated response:
        0.00-0.29 -> LOW      (notable but not alarming)
        0.30-0.59 -> MODERATE (warrants HealthSupervisor awareness)
        0.60-0.84 -> HIGH     (warrants Brain awareness)
        0.85-1.00 -> CRITICAL (immediate coordinated response needed)
    """
    if raw_score <= 0:
        return ThreatLevel.NONE
    if raw_score < 0.30:
        return ThreatLevel.LOW
    if raw_score < 0.60:
        return ThreatLevel.MODERATE
    if raw_score < 0.85:
        return ThreatLevel.HIGH
    return ThreatLevel.CRITICAL


def threat_level_order(level: str) -> int:
    return _LEVEL_ORDER[level]


def is_at_least(level: str, minimum: str) -> bool:
    return _LEVEL_ORDER[level] >= _LEVEL_ORDER[minimum]


def max_threat_level(levels: list[str]) -> str:
    result = ThreatLevel.NONE
    for level in levels:
        if _LEVEL_ORDER[level] > _LEVEL_ORDER[result]:
            result = level
    return result


class RiskAssessmentLayer:
    """Classifies threat severity and advises on escalation routing.

    Risk assessment advises -- it does NOT decide outcomes. Thresholds
    are explicit and auditable.
    """

    def __init__(self) -> None:
        self._thresholds = {"brain": ThreatLevel.HIGH, "health_supervisor": ThreatLevel.MODERATE}

    def classify(self, raw_score: float) -> str:
        return classify_score(raw_score)

    def should_escalate_to_brain(self, threat: Threat) -> bool:
        return is_at_least(threat.level, self._thresholds["brain"])

    def should_escalate_to_health_supervisor(self, threat: Threat) -> bool:
        return is_at_least(threat.level, self._thresholds["health_supervisor"])

    def summarize(self, threats: list[Threat]) -> dict:
        """Summarise a collection of active threats into a single
        dominant level and averaged confidence."""
        if not threats:
            return {"dominant": ThreatLevel.NONE, "confidence": 1.0}

        sorted_threats = sorted(threats, key=lambda t: _LEVEL_ORDER[t.level], reverse=True)
        avg_confidence = sum(t.confidence for t in threats) / len(threats)

        return {"dominant": sorted_threats[0].level, "confidence": avg_confidence}
