from security.exceptions import PrivacyViolationError
from security.privacy import PrivacyClassification, PrivacyLayer
from security.models import TrustLevel


def test_unclassified_fields_pass_through() -> None:
    privacy = PrivacyLayer()
    result = privacy.shield({"public_field": "visible"}, TrustLevel.BLOCKED)
    assert result == {"public_field": "visible"}


def test_classified_field_redacted_below_trust() -> None:
    privacy = PrivacyLayer()
    privacy.classify(PrivacyClassification("internal_state", TrustLevel.TRUSTED))
    result = privacy.shield({"internal_state": "secret"}, TrustLevel.LIMITED)
    assert result["internal_state"] == "<redacted>"


def test_classified_field_visible_at_or_above_trust() -> None:
    privacy = PrivacyLayer()
    privacy.classify(PrivacyClassification("internal_state", TrustLevel.TRUSTED))
    result = privacy.shield({"internal_state": "secret"}, TrustLevel.TRUSTED)
    assert result["internal_state"] == "secret"


def test_custom_redacted_value_is_used() -> None:
    privacy = PrivacyLayer()
    privacy.classify(PrivacyClassification("memory_id", TrustLevel.TRUSTED, redacted_value=None))
    result = privacy.shield({"memory_id": "mem-42"}, TrustLevel.BLOCKED)
    assert result["memory_id"] is None


def test_enforce_strict_raises_when_trust_insufficient() -> None:
    privacy = PrivacyLayer()
    privacy.classify(PrivacyClassification("private_memory", TrustLevel.TRUSTED))
    try:
        privacy.enforce_strict("private_memory", TrustLevel.VERIFIED)
        assert False, "expected PrivacyViolationError"
    except PrivacyViolationError:
        pass


def test_enforce_strict_passes_when_trust_sufficient() -> None:
    privacy = PrivacyLayer()
    privacy.classify(PrivacyClassification("private_memory", TrustLevel.TRUSTED))
    privacy.enforce_strict("private_memory", TrustLevel.TRUSTED)  # no raise
