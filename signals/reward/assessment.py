"""Reward Assessment Engine.

Converts a raw, component-reported outcome strength into a normalized
magnitude, a discrete RewardLevel, and a confidence estimate. Contains no
knowledge of categories, provenance, or persistence: only the math of
"how strong" and "how sure".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .types import RewardLevel


@dataclass(frozen=True, slots=True)
class LevelThresholds:
    """Lower bounds (inclusive) of normalized magnitude for each level above NONE."""
    minor: float = 0.15
    moderate: float = 0.40
    high: float = 0.65
    exceptional: float = 0.85

    def __post_init__(self) -> None:
        ordered = (self.minor, self.moderate, self.high, self.exceptional)
        if list(ordered) != sorted(ordered):
            raise ValueError("level thresholds must be strictly increasing")


@dataclass(frozen=True, slots=True)
class AssessmentResult:
    level: RewardLevel
    magnitude: float
    confidence: float


class RewardAssessmentEngine:
    """Normalizes raw strength into magnitude/level and estimates confidence."""

    def __init__(
        self,
        thresholds: LevelThresholds | None = None,
        *,
        normalization_scale: float = 1.0,
    ) -> None:
        self._thresholds = thresholds or LevelThresholds()
        if normalization_scale <= 0:
            raise ValueError("normalization_scale must be positive")
        self._scale = normalization_scale

    def assess(self, raw_strength: float, evidence_quality: float) -> AssessmentResult:
        if raw_strength < 0:
            raise ValueError("raw_strength cannot be negative")
        evidence_quality = _clamp(evidence_quality, 0.0, 1.0)

        magnitude = _clamp(self._normalize(raw_strength), 0.0, 1.0)
        level = self._level_for(magnitude)
        confidence = self._confidence_for(magnitude, evidence_quality)
        return AssessmentResult(level=level, magnitude=magnitude, confidence=confidence)

    def _normalize(self, raw_strength: float) -> float:
        # Saturating curve: large raw_strength asymptotically approaches
        # 1.0 instead of growing unbounded, so a single outlier outcome
        # cannot dominate downstream reinforcement.
        return 1.0 - math.exp(-raw_strength / self._scale)

    def _level_for(self, magnitude: float) -> RewardLevel:
        t = self._thresholds
        if magnitude >= t.exceptional:
            return RewardLevel.EXCEPTIONAL
        if magnitude >= t.high:
            return RewardLevel.HIGH
        if magnitude >= t.moderate:
            return RewardLevel.MODERATE
        if magnitude >= t.minor:
            return RewardLevel.MINOR
        return RewardLevel.NONE

    @staticmethod
    def _confidence_for(magnitude: float, evidence_quality: float) -> float:
        # Confidence rewards strong evidence quality AND a magnitude that
        # isn't borderline: values near 0 or 1 are treated as more
        # certain than values hovering near a threshold boundary.
        decisiveness = abs(magnitude - 0.5) * 2.0
        return _clamp(0.5 * evidence_quality + 0.5 * decisiveness, 0.0, 1.0)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
