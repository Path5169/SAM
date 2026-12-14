"""Python port of threat_monitor/quarantine/QuarantineEngine.ts."""

from __future__ import annotations

import time

from .types import QuarantineAction, QuarantineRecommendation, Threat, ThreatLevel
from .utils import generate_id


class QuarantineEngine:
    """Generates quarantine recommendations proportional to threat
    severity.

    The Threat Monitor recommends -- it does NOT execute. The HealthSupervisor
    coordinates. The Brain authorizes strategic decisions.

    Action selection follows the principle of minimum necessary
    intervention: use the least disruptive containment that fits the
    threat level.
    """

    def recommend(self, threat: Threat) -> QuarantineRecommendation:
        action = self._select_action(threat)
        return QuarantineRecommendation(
            id=generate_id(),
            threat=threat,
            action=action,
            target_component=threat.source,
            rationale=self._build_rationale(threat, action),
            timestamp=time.time() * 1000.0,
        )

    @staticmethod
    def _select_action(threat: Threat) -> str:
        return {
            ThreatLevel.CRITICAL: QuarantineAction.ISOLATE_ORGAN,
            ThreatLevel.HIGH: QuarantineAction.SUSPEND_INTERACTIONS,
            ThreatLevel.MODERATE: QuarantineAction.DISABLE_CAPABILITY,
        }.get(threat.level, QuarantineAction.HEIGHTENED_OBSERVATION)

    @staticmethod
    def _build_rationale(threat: Threat, action: str) -> str:
        conf = f"{threat.confidence * 100:.1f}"
        return (
            f'Pattern "{threat.pattern}" in "{threat.source.name}" '
            f"classified as {threat.level} (confidence {conf}%). "
            f"Recommended containment: {action}."
        )
