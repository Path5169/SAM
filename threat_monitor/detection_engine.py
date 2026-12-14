"""Python port of threat_monitor/detection/ThreatDetectionEngine.ts."""

from __future__ import annotations

import time
from typing import Optional

from .detectors import BehaviorDetector, CommunicationDetector, IntegrityDetector, LifecycleDetector
from .risk import RiskAssessmentLayer
from .self_registry import SelfRegistry
from .types import Observation, Threat
from .utils import generate_id


class ThreatDetectionEngine:
    """Routes every observation through the detector chain.

    Returns a fully-formed Threat when a detector fires, None
    otherwise.

    Detection is explicit and explainable -- no opaque scoring models.
    Each detector is responsible for a single category of signal.
    """

    def __init__(self, self_registry: SelfRegistry, risk: RiskAssessmentLayer) -> None:
        self._self_registry = self_registry
        self._risk = risk
        self._behavior = BehaviorDetector()
        self._communication = CommunicationDetector()
        self._integrity = IntegrityDetector()
        self._lifecycle = LifecycleDetector()

    def evaluate(self, observation: Observation) -> Optional[Threat]:
        """Evaluate a single observation. Returns a Threat if any
        detector fires, None if observation is clean."""
        result = (
            self._behavior.detect(observation, self._self_registry)
            or self._communication.detect(observation, self._self_registry)
            or self._integrity.detect(observation)
            or self._lifecycle.detect(observation)
        )

        if result is None or not result.detected:
            return None

        return Threat(
            id=generate_id(),
            level=self._risk.classify(result.raw_score),
            confidence=result.raw_score,
            source=observation.source,
            pattern=result.pattern,
            description=result.description,
            detected_at=time.time() * 1000.0,
            evidence=result.evidence,
        )
