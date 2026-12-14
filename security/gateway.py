"""Surface Interaction Gateway: the application's first point of contact.

It orchestrates the Boundary Manager, Trust Evaluation Layer, and Access
Control Engine for every inbound or outbound crossing, signals the outcome
to the Event Bus, Incident Signals, Reward, and Threat Monitor as
appropriate, and routes approved requests to whichever internal component has
bound a handler for that capability.

The Gateway is the doorway, not the house: it never decides what an approved
request *does* once inside: that's the bound handler's job, owned by
whichever component registered it.
"""

from __future__ import annotations

from typing import Callable

from security.access_control import AccessControlEngine
from security.boundary import BoundaryManager
from security.exceptions import BoundaryViolationError
from security.interfaces import (
    ThreatMonitorReporter,
    EventBusSignaler,
    PainSignalEmitter,
    RewardSignalEmitter,
)
from security.models import (
    AccessDecision,
    AccessRequest,
    BoundaryDirection,
    BoundaryEvent,
    BoundaryViolation,
    InteractionOutcome,
)
from security.trust import TrustEvaluationLayer

RouteHandler = Callable[[AccessRequest], object]

_SUSPICIOUS_MARKERS = ("no access policy", "below required", "below '")


def _looks_suspicious(reason: str) -> bool:
    return any(marker in reason for marker in _SUSPICIOUS_MARKERS)


class SurfaceInteractionGateway:
    def __init__(
        self,
        boundary: BoundaryManager,
        access_control: AccessControlEngine,
        trust: TrustEvaluationLayer,
        event_bus: EventBusSignaler,
        threat_monitor: ThreatMonitorReporter,
        incidents: PainSignalEmitter,
        reward: RewardSignalEmitter,
    ) -> None:
        self._boundary = boundary
        self._access_control = access_control
        self._trust = trust
        self._event_bus = event_bus
        self._threat_monitor = threat_monitor
        self._incidents = incidents
        self._reward = reward
        self._routes: dict[str, RouteHandler] = {}

    def register_route(self, capability: str, handler: RouteHandler) -> None:
        """Wire an approved capability to the internal component that owns it."""
        self._routes[capability] = handler

    def receive(self, request: AccessRequest) -> tuple[AccessDecision, object | None]:
        try:
            if request.direction is BoundaryDirection.INBOUND:
                self._boundary.validate_entry(request)
            else:
                self._boundary.validate_exit(request)
        except BoundaryViolationError as exc:
            return self._reject_at_boundary(request, exc), None

        trust_level = self._trust.evaluate(request.source_id)
        decision = self._access_control.evaluate(request, trust_level)
        self._finalize(request, decision)

        if not decision.approved:
            return decision, None

        handler = self._routes.get(request.capability)
        if handler is None:
            unrouted = AccessDecision(
                request_id=request.request_id,
                approved=False,
                reason=f"no internal route bound for capability '{request.capability}'",
                evaluated_trust=trust_level,
                source_id=request.source_id,
            )
            return unrouted, None

        return decision, handler(request)

    def _reject_at_boundary(self, request: AccessRequest, exc: BoundaryViolationError) -> AccessDecision:
        violation = BoundaryViolation(source_id=request.source_id, severity=3, description=str(exc))
        self._boundary.record_violation(violation)
        self._incidents.emit_boundary_distress(violation)
        decision = AccessDecision(
            request_id=request.request_id,
            approved=False,
            reason=str(exc),
            evaluated_trust=self._trust.evaluate(request.source_id),
            source_id=request.source_id,
        )
        self._finalize(request, decision)
        return decision

    def _finalize(self, request: AccessRequest, decision: AccessDecision) -> None:
        outcome = InteractionOutcome.APPROVED if decision.approved else InteractionOutcome.DENIED
        event = BoundaryEvent(
            direction=request.direction,
            outcome=outcome,
            source_id=request.source_id,
            detail=decision.reason,
        )
        self._boundary.record_event(event)
        self._event_bus.signal_boundary_event(event)

        if decision.approved:
            self._trust.record_success(request.source_id)
            self._reward.record_safe_interaction(request.source_id, request.capability)
        else:
            self._trust.record_denial(request.source_id)
            if _looks_suspicious(decision.reason):
                self._threat_monitor.report_suspicious_interaction(request.source_id, decision.reason)
