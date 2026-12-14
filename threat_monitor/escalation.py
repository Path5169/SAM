"""Python port of threat_monitor/escalation/EscalationFramework.ts."""

from __future__ import annotations

import time
from typing import Optional

from .diagnostics import Diagnostics
from .interfaces import BrainEscalationReceiver, HealthSupervisorEscalationReceiver
from .types import EscalationSignal, EscalationTarget, QuarantineRecommendation, Threat
from .utils import generate_id


class EscalationFramework:
    """Routes escalation signals to the appropriate components.

    The Threat Monitor escalates -- it does NOT execute recovery. The
    HealthSupervisor coordinates. The Brain authorizes strategic decisions.

    Brain and HealthSupervisor receivers are optional at construction time to
    allow the Threat Monitor to operate in isolation during startup or
    testing.
    """

    def __init__(
        self,
        brain: Optional[BrainEscalationReceiver],
        health_supervisor: Optional[HealthSupervisorEscalationReceiver],
        diagnostics: Diagnostics,
    ) -> None:
        self._brain = brain
        self._health_supervisor = health_supervisor
        self._diagnostics = diagnostics

    def escalate_to_brain(self, threat: Threat) -> EscalationSignal:
        signal = self._build_signal(
            threat, EscalationTarget.BRAIN,
            f'Threat "{threat.pattern}" ({threat.level}) in "{threat.source.name}". '
            f"Conscious awareness requested.",
        )
        self._diagnostics.record_escalation(signal)
        if self._brain is not None:
            self._brain.receive_threat_escalation(signal)
        return signal

    def escalate_to_health_supervisor(self, threat: Threat) -> EscalationSignal:
        signal = self._build_signal(
            threat, EscalationTarget.HEART,
            f'Threat "{threat.pattern}" ({threat.level}) in "{threat.source.name}". '
            f"Lifecycle coordination may be required.",
        )
        self._diagnostics.record_escalation(signal)
        if self._health_supervisor is not None:
            self._health_supervisor.receive_threat_escalation(signal)
        return signal

    def forward_quarantine_recommendation(self, rec: QuarantineRecommendation) -> None:
        self._diagnostics.record_quarantine_recommendation(rec)
        if self._health_supervisor is not None:
            self._health_supervisor.receive_quarantine_recommendation(rec)

    @staticmethod
    def _build_signal(threat: Threat, target: str, recommendation: str) -> EscalationSignal:
        return EscalationSignal(
            id=generate_id(),
            threat=threat,
            target=target,
            recommendation=recommendation,
            timestamp=time.time() * 1000.0,
        )
