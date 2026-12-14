from security.exposure import ExposureManager, ExposureProfile
from security.models import ExposureLevel, ExposureQuery, TrustLevel


def test_unregistered_resource_defaults_to_private() -> None:
    exposure = ExposureManager()
    decision = exposure.evaluate(ExposureQuery("unknown", "user-1", TrustLevel.TRUSTED))
    assert decision.visible is False


def test_public_resource_visible_to_anyone() -> None:
    exposure = ExposureManager()
    exposure.register_resource(ExposureProfile("capabilities_list", ExposureLevel.PUBLIC))
    decision = exposure.evaluate(ExposureQuery("capabilities_list", "anyone", TrustLevel.BLOCKED))
    assert decision.visible is True


def test_protected_resource_requires_verified_trust() -> None:
    exposure = ExposureManager()
    exposure.register_resource(ExposureProfile("diagnostics_summary", ExposureLevel.PROTECTED))
    denied = exposure.evaluate(ExposureQuery("diagnostics_summary", "user-1", TrustLevel.LIMITED))
    approved = exposure.evaluate(ExposureQuery("diagnostics_summary", "user-1", TrustLevel.VERIFIED))
    assert denied.visible is False
    assert approved.visible is True


def test_reduced_exposure_hides_everything_but_public() -> None:
    exposure = ExposureManager()
    exposure.register_resource(ExposureProfile("public_status", ExposureLevel.PUBLIC))
    exposure.register_resource(ExposureProfile("internal_metrics", ExposureLevel.LIMITED))
    exposure.enter_reduced_exposure()

    public_decision = exposure.evaluate(ExposureQuery("public_status", "user-1", TrustLevel.TRUSTED))
    limited_decision = exposure.evaluate(ExposureQuery("internal_metrics", "user-1", TrustLevel.TRUSTED))

    assert public_decision.visible is True
    assert limited_decision.visible is False


def test_public_surface_lists_only_public_resources() -> None:
    exposure = ExposureManager()
    exposure.register_resource(ExposureProfile("a", ExposureLevel.PUBLIC))
    exposure.register_resource(ExposureProfile("b", ExposureLevel.PRIVATE))
    assert exposure.public_surface() == ["a"]


def test_minimize_returns_registered_minimized_view() -> None:
    exposure = ExposureManager()
    exposure.register_resource(ExposureProfile("status", ExposureLevel.PUBLIC, minimized_view={"ok": True}))
    assert exposure.minimize("status") == {"ok": True}
    assert exposure.minimize("missing") is None
