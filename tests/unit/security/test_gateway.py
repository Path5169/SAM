from security.access_control import AccessControlEngine, CapabilityPolicy
from security.boundary import BoundaryManager
from security.gateway import SurfaceInteractionGateway
from security.interfaces import (
    NullThreatMonitorReporter,
    NullEventBusSignaler,
    NullPainSignalEmitter,
    NullRewardSignalEmitter,
)
from security.models import AccessRequest, BoundaryDirection, SourceType, TrustLevel
from security.trust import TrustEvaluationLayer


def _build_gateway() -> tuple[SurfaceInteractionGateway, AccessControlEngine, TrustEvaluationLayer]:
    boundary = BoundaryManager()
    access_control = AccessControlEngine()
    trust = TrustEvaluationLayer()
    gateway = SurfaceInteractionGateway(
        boundary=boundary,
        access_control=access_control,
        trust=trust,
        event_bus=NullEventBusSignaler(),
        threat_monitor=NullThreatMonitorReporter(),
        incidents=NullPainSignalEmitter(),
        reward=NullRewardSignalEmitter(),
    )
    return gateway, access_control, trust


def test_approved_request_routes_to_bound_handler() -> None:
    gateway, access_control, trust = _build_gateway()
    access_control.register_policy(CapabilityPolicy("ask_question", TrustLevel.RESTRICTED))
    received: list[str] = []
    gateway.register_route("ask_question", lambda r: received.append(r.source_id) or "handled")

    request = AccessRequest(
        source_id="user-1",
        source_type=SourceType.USER,
        capability="ask_question",
        direction=BoundaryDirection.INBOUND,
    )
    decision, result = gateway.receive(request)

    assert decision.approved is True
    assert result == "handled"
    assert received == ["user-1"]


def test_denied_request_never_reaches_handler() -> None:
    gateway, access_control, _ = _build_gateway()
    access_control.register_policy(CapabilityPolicy("admin_action", TrustLevel.TRUSTED))
    handler_called = []
    gateway.register_route("admin_action", lambda r: handler_called.append(True))

    request = AccessRequest(
        source_id="unknown-user",
        source_type=SourceType.USER,
        capability="admin_action",
        direction=BoundaryDirection.INBOUND,
    )
    decision, result = gateway.receive(request)

    assert decision.approved is False
    assert result is None
    assert handler_called == []


def test_unrouted_capability_is_rejected_even_if_policy_allows() -> None:
    gateway, access_control, _ = _build_gateway()
    access_control.register_policy(CapabilityPolicy("no_handler_yet", TrustLevel.RESTRICTED))

    request = AccessRequest(
        source_id="user-1",
        source_type=SourceType.USER,
        capability="no_handler_yet",
        direction=BoundaryDirection.INBOUND,
    )
    decision, result = gateway.receive(request)
    assert decision.approved is False
    assert "no internal route" in decision.reason
    assert result is None


def test_successful_interaction_raises_requester_trust_over_time() -> None:
    gateway, access_control, trust = _build_gateway()
    access_control.register_policy(CapabilityPolicy("ping", TrustLevel.RESTRICTED))
    gateway.register_route("ping", lambda r: "pong")

    for _ in range(15):
        request = AccessRequest(
            source_id="reliable-service",
            source_type=SourceType.SERVICE,
            capability="ping",
            direction=BoundaryDirection.INBOUND,
        )
        gateway.receive(request)

    assert trust.evaluate("reliable-service") in (TrustLevel.VERIFIED, TrustLevel.TRUSTED)
