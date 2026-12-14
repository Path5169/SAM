from security.access_control import AccessControlEngine, CapabilityPolicy
from security.boundary import BoundaryManager
from security.diagnostics import BoundaryDiagnostics
from security.exposure import ExposureManager, ExposureProfile
from security.models import AccessRequest, BoundaryDirection, ExposureLevel, SourceType, TrustLevel
from security.trust import TrustEvaluationLayer


def test_generate_report_aggregates_subsystem_state() -> None:
    boundary = BoundaryManager()
    access_control = AccessControlEngine()
    exposure = ExposureManager()
    trust = TrustEvaluationLayer()
    diagnostics = BoundaryDiagnostics(boundary, access_control, exposure, trust)

    access_control.register_policy(CapabilityPolicy("read_status", TrustLevel.RESTRICTED))
    exposure.register_resource(ExposureProfile("read_status", ExposureLevel.PUBLIC))

    request = AccessRequest(
        source_id="user-1",
        source_type=SourceType.USER,
        capability="read_status",
        direction=BoundaryDirection.INBOUND,
    )
    access_control.evaluate(request, trust.evaluate("user-1"))

    report = diagnostics.generate_report()

    assert report.boundary_integrity == 1.0
    assert report.public_surface == ["read_status"]
    assert len(report.access_history) == 1


def test_protection_metrics_compute_approval_rate() -> None:
    boundary = BoundaryManager()
    access_control = AccessControlEngine()
    exposure = ExposureManager()
    trust = TrustEvaluationLayer()
    diagnostics = BoundaryDiagnostics(boundary, access_control, exposure, trust)

    access_control.register_policy(CapabilityPolicy("read_status", TrustLevel.TRUSTED))
    denied_request = AccessRequest(
        source_id="user-1",
        source_type=SourceType.USER,
        capability="read_status",
        direction=BoundaryDirection.INBOUND,
    )
    access_control.evaluate(denied_request, TrustLevel.RESTRICTED)

    metrics = diagnostics.protection_metrics()
    assert metrics["total_interactions"] == 1
    assert metrics["denied_interactions"] == 1
    assert metrics["approval_rate"] == 0.0
