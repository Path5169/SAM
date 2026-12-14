from security.access_control import AccessControlEngine, CapabilityPolicy
from security.models import AccessRequest, BoundaryDirection, SourceType, TrustLevel


def _request(capability: str = "read_status") -> AccessRequest:
    return AccessRequest(
        source_id="app-1",
        source_type=SourceType.APPLICATION,
        capability=capability,
        direction=BoundaryDirection.INBOUND,
    )


def test_unregistered_capability_is_denied() -> None:
    engine = AccessControlEngine()
    decision = engine.evaluate(_request(), TrustLevel.TRUSTED)
    assert decision.approved is False
    assert "no access policy" in decision.reason


def test_insufficient_trust_is_denied() -> None:
    engine = AccessControlEngine()
    engine.register_policy(CapabilityPolicy("read_status", TrustLevel.VERIFIED))
    decision = engine.evaluate(_request(), TrustLevel.LIMITED)
    assert decision.approved is False


def test_sufficient_trust_is_approved() -> None:
    engine = AccessControlEngine()
    engine.register_policy(CapabilityPolicy("read_status", TrustLevel.VERIFIED))
    decision = engine.evaluate(_request(), TrustLevel.TRUSTED)
    assert decision.approved is True


def test_history_is_filterable_by_source() -> None:
    engine = AccessControlEngine()
    engine.register_policy(CapabilityPolicy("read_status", TrustLevel.RESTRICTED))
    engine.evaluate(_request(), TrustLevel.TRUSTED)
    other = AccessRequest(
        source_id="app-2",
        source_type=SourceType.APPLICATION,
        capability="read_status",
        direction=BoundaryDirection.INBOUND,
    )
    engine.evaluate(other, TrustLevel.TRUSTED)

    assert len(engine.history_for("app-1")) == 1
    assert len(engine.all_history()) == 2
