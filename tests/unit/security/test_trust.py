from security.trust import TrustEvaluationLayer
from security.models import TrustLevel


def test_unknown_source_starts_restricted_leaning() -> None:
    trust = TrustEvaluationLayer()
    assert trust.evaluate("new-source") == TrustLevel.RESTRICTED


def test_repeated_success_raises_trust_level() -> None:
    trust = TrustEvaluationLayer()
    for _ in range(20):
        trust.record_success("good-actor")
    assert trust.evaluate("good-actor") == TrustLevel.TRUSTED


def test_violation_drops_trust_sharply() -> None:
    trust = TrustEvaluationLayer()
    for _ in range(20):
        trust.record_success("actor")
    assert trust.evaluate("actor") == TrustLevel.TRUSTED
    trust.record_violation("actor")
    assert trust.evaluate("actor") != TrustLevel.TRUSTED


def test_set_trust_overrides_score() -> None:
    trust = TrustEvaluationLayer()
    trust.set_trust("verified-partner", TrustLevel.VERIFIED, score=0.75)
    record = trust.record_for("verified-partner")
    assert record is not None
    assert record.level == TrustLevel.VERIFIED
    assert record.score == 0.75


def test_stale_records_and_purge() -> None:
    trust = TrustEvaluationLayer()
    trust.record_success("old-actor")
    record = trust.record_for("old-actor")
    assert record is not None
    record.last_updated -= 1000  # simulate age without sleeping in the test

    stale = trust.stale_records(older_than_seconds=10)
    assert stale == ["old-actor"]

    trust.purge(stale)
    assert trust.record_for("old-actor") is None
