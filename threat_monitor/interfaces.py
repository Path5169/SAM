"""
Python port of threat_monitor/interfaces/external.ts.

Interfaces the Threat Monitor expects from other components. These are
contracts only (Protocols) -- no implementations live here. Each component
owns its own implementation of these interfaces.
"""

from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable

from .types import EscalationSignal, QuarantineRecommendation


@runtime_checkable
class BrainEscalationReceiver(Protocol):
    """What the Threat Monitor requires from the Brain. Brain receives
    threat escalations that warrant conscious awareness."""

    def receive_threat_escalation(self, signal: EscalationSignal) -> None: ...


@runtime_checkable
class HealthSupervisorEscalationReceiver(Protocol):
    """What the Threat Monitor requires from the HealthSupervisor. HealthSupervisor receives
    escalations that may require lifecycle coordination, and all
    quarantine recommendations for consideration."""

    def receive_threat_escalation(self, signal: EscalationSignal) -> None: ...
    def receive_quarantine_recommendation(self, recommendation: QuarantineRecommendation) -> None: ...


ObservationHandler = Callable[[dict], None]


@runtime_checkable
class EventBusObservationBus(Protocol):
    """What the Threat Monitor requires from the Event Bus. Used
    to subscribe to cross-component signals without becoming a second
    communication layer.

    FUTURE: implemented by the Event Bus.
    """

    def subscribe(self, channel: str, handler: ObservationHandler) -> None: ...
    def unsubscribe(self, channel: str, handler: ObservationHandler) -> None: ...
