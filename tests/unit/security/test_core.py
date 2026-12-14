from security.core import SecurityCore
from security.models import AccessRequest, BoundaryDirection, ExposureLevel, SourceType, TrustLevel


def _request(source_id: str, capability: str, direction: BoundaryDirection = BoundaryDirection.INBOUND) -> AccessRequest:
    return AccessRequest(source_id=source_id, source_type=SourceType.USER, capability=capability, direction=direction)


def test_external_request_reaches_internal_component_when_approved() -> None:
    """External Source -> Gateway -> Access Control -> Approved -> Internal Component."""
    security = SecurityCore()
    security.define_capability("ask_question", minimum_trust=TrustLevel.RESTRICTED)
    security.bind_route("ask_question", lambda r: f"answered for {r.source_id}")

    decision, result = security.handle_request(_request("user-1", "ask_question"))

    assert decision.approved is True
    assert result == "answered for user-1"


def test_unauthorized_access_is_denied_and_diagnostics_updated() -> None:
    """External Request -> Trust Evaluation -> Risk Threshold Exceeded -> Access Denied -> Diagnostics Updated."""
    security = SecurityCore()
    security.define_capability("admin_override", minimum_trust=TrustLevel.TRUSTED)
    security.bind_route("admin_override", lambda r: "should not run")

    decision, result = security.handle_request(_request("stranger", "admin_override"))

    assert decision.approved is False
    assert result is None
    report = security.generate_diagnostics()
    assert any(d.approved is False for d in report.access_history)


def test_privacy_protection_denies_internal_state_disclosure() -> None:
    """Request For Internal State -> Privacy Layer -> Protected Information -> Exposure Denied."""
    security = SecurityCore()
    security.define_privacy("internal_state", minimum_trust=TrustLevel.TRUSTED)

    payload = {"internal_state": "raw component telemetry", "status": "ok"}
    shielded = security.shielded_view(payload, requester_id="casual-app")

    assert shielded["internal_state"] == "<redacted>"
    assert shielded["status"] == "ok"


def test_trusted_integration_is_approved_and_logged() -> None:
    """Verified Source -> Trust Evaluation -> Approved Interaction -> Boundary Logs Updated."""
    security = SecurityCore()
    security.define_capability("read_diagnostics", minimum_trust=TrustLevel.VERIFIED)
    security.bind_route("read_diagnostics", lambda r: "diagnostics payload")
    security.trust.set_trust("partner-service", TrustLevel.VERIFIED, score=0.75)

    decision, result = security.handle_request(_request("partner-service", "read_diagnostics"))

    assert decision.approved is True
    assert result == "diagnostics payload"
    events = security.boundary.recent_events()
    assert any(e.source_id == "partner-service" for e in events)


def test_sleep_mode_reduces_exposure_to_public_only() -> None:
    """Sleep State Activated -> Security Exposure Reduced -> Only Critical Interfaces Remain Active."""
    security = SecurityCore()
    security.define_exposure("heartbeat_status", ExposureLevel.PUBLIC)
    security.define_exposure("capability_catalog", ExposureLevel.LIMITED)

    class RecoveringSleepSystem:
        def is_recovering(self) -> bool:
            return True

    security._idle_cycle = RecoveringSleepSystem()  # simulate Idle Cycle reporting recovery
    security.sync_with_idle_cycle()

    heartbeat = security.query_exposure("heartbeat_status", requester_id="any-observer")
    catalog = security.query_exposure("capability_catalog", requester_id="any-observer")

    assert heartbeat.visible is True
    assert catalog.visible is False


def test_run_cleanup_cycle_purges_stale_trust_records() -> None:
    security = SecurityCore()
    security.trust.record_success("dormant-source")
    record = security.trust.record_for("dormant-source")
    assert record is not None
    record.last_updated -= 10_000

    requested: list[list[str]] = []

    class TrackingMaintenance:
        def request_cleanup(self, record_ids: list[str]) -> None:
            requested.append(record_ids)

    security._maintenance = TrackingMaintenance()
    security.run_cleanup_cycle(older_than_seconds=100)

    assert requested == [["dormant-source"]]
    assert security.trust.record_for("dormant-source") is None
