"""Reward Generator.

Transforms a reported beneficial outcome into a fully-formed RewardSignal:
runs the raw strength through the Assessment Engine, attaches provenance,
and derives a stable pattern_key. Returns None when the assessed level is
NONE by default: a non-event is not, by itself, worth recording.
"""
from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Callable

from .assessment import RewardAssessmentEngine
from .categories import RewardCategoryRegistry
from .types import OutcomeReport, Provenance, RewardLevel, RewardSignal, utcnow


class RewardGenerator:
    def __init__(
        self,
        assessment_engine: RewardAssessmentEngine,
        *,
        clock: Callable[[], datetime] = utcnow,
        record_none_level: bool = False,
    ) -> None:
        self._assessment_engine = assessment_engine
        self._clock = clock
        self._record_none_level = record_none_level

    def generate(self, report: OutcomeReport) -> RewardSignal | None:
        if not RewardCategoryRegistry.is_known(report.category_key):
            raise ValueError(f"unknown reward category '{report.category_key}'")

        result = self._assessment_engine.assess(report.raw_strength, report.evidence_quality)
        if result.level is RewardLevel.NONE and not self._record_none_level:
            return None

        provenance = Provenance(
            source_component=report.source_component,
            originating_event=report.description,
            observed_at=report.occurred_at or self._clock(),
            evidence=report.metrics,
        )
        return RewardSignal.new(
            category_key=report.category_key,
            level=result.level,
            magnitude=result.magnitude,
            confidence=result.confidence,
            pattern_key=report.pattern_key or self._derive_pattern_key(report),
            provenance=provenance,
            created_at=provenance.observed_at,
        )

    @staticmethod
    def _derive_pattern_key(report: OutcomeReport) -> str:
        digest = hashlib.sha1(report.description.strip().lower().encode("utf-8")).hexdigest()[:10]
        return f"{report.category_key}:{digest}"
