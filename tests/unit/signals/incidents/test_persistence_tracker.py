from datetime import datetime, timedelta, timezone

from signals.incidents.models import PainState
from signals.incidents.persistence_tracker import PersistenceTracker
from signals.incidents.types import PainCategory, Severity


def _state(occurrence_count: int = 1, severity: Severity = Severity.MODERATE) -> PainState:
    return PainState(
        pain_id="p1",
        category=PainCategory.OPERATIONAL,
        source_component="muscular_system",
        severity=severity,
        occurrence_count=occurrence_count,
    )


def test_short_lived_low_occurrence_pain_is_not_chronic():
    tracker = PersistenceTracker(chronic_duration=timedelta(hours=1), chronic_occurrence_threshold=10)
    verdict = tracker.evaluate(_state(occurrence_count=1), datetime.now(timezone.utc))
    assert verdict.is_chronic is False
    assert verdict.should_escalate_severity is False


def test_high_occurrence_count_triggers_chronic_classification():
    tracker = PersistenceTracker(chronic_duration=timedelta(hours=1), chronic_occurrence_threshold=3)
    verdict = tracker.evaluate(_state(occurrence_count=3), datetime.now(timezone.utc))
    assert verdict.is_chronic is True
    assert verdict.should_escalate_severity is True
    assert verdict.escalated_severity == Severity.SEVERE


def test_old_duration_triggers_chronic_classification():
    tracker = PersistenceTracker(chronic_duration=timedelta(minutes=5), chronic_occurrence_threshold=1000)
    state = _state(occurrence_count=1)
    state.first_observed = datetime.now(timezone.utc) - timedelta(minutes=10)
    verdict = tracker.evaluate(state, datetime.now(timezone.utc))
    assert verdict.is_chronic is True


def test_critical_severity_is_never_escalated_further():
    tracker = PersistenceTracker(chronic_duration=timedelta(hours=1), chronic_occurrence_threshold=1)
    verdict = tracker.evaluate(_state(occurrence_count=5, severity=Severity.CRITICAL), datetime.now(timezone.utc))
    assert verdict.is_chronic is True
    assert verdict.should_escalate_severity is False
    assert verdict.escalated_severity == Severity.CRITICAL
