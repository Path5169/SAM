from datetime import timedelta

from signals.incidents.models import PainState
from signals.incidents.recovery_monitor import RecoveryMonitor
from signals.incidents.types import PainCategory, PainStatus, Severity


def _state(severity: Severity) -> PainState:
    return PainState(pain_id="p1", category=PainCategory.RESOURCE, source_component="x", severity=severity)


def test_recovery_decreases_severity_by_one_step():
    monitor = RecoveryMonitor()
    state = _state(Severity.SEVERE)
    monitor.observe_recovery(state)
    assert state.severity == Severity.MODERATE
    assert state.status == PainStatus.RECOVERING


def test_recovery_from_notice_resolves_fully():
    monitor = RecoveryMonitor()
    state = _state(Severity.NOTICE)
    monitor.observe_recovery(state)
    assert state.severity == Severity.NONE
    assert state.status == PainStatus.RESOLVED
    assert state.resolved_at is not None


def test_recovery_on_already_none_marks_resolved_without_error():
    monitor = RecoveryMonitor()
    state = _state(Severity.NONE)
    monitor.observe_recovery(state)
    assert state.status == PainStatus.RESOLVED


def test_decay_idle_states_only_affects_states_past_threshold():
    monitor = RecoveryMonitor()
    fresh = _state(Severity.MODERATE)
    stale = _state(Severity.MODERATE)
    stale.last_observed = stale.last_observed - timedelta(hours=1)

    decayed = monitor.decay_idle_states([fresh, stale], idle_after=timedelta(minutes=30))

    assert stale in decayed
    assert fresh not in decayed
    assert stale.severity == Severity.MILD
    assert fresh.severity == Severity.MODERATE
