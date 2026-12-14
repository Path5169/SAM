from datetime import timedelta

from signals.incidents.escalation.framework import EscalationFramework
from signals.incidents.models import PainEvidence
from signals.incidents.pain_core import PainCore
from signals.incidents.persistence_tracker import PersistenceTracker
from signals.incidents.types import PainCategory, PainStatus, Severity


class _Sink:
    def __init__(self):
        self.calls = []

    def notify_distress(self, snapshot, reason):
        self.calls.append((snapshot, reason))


def _activated_core(**kwargs) -> PainCore:
    core = PainCore(**kwargs)
    core.lifecycle.initialize()
    core.lifecycle.activate()
    return core


def test_intake_creates_a_new_pain_state():
    core = _activated_core()
    evidence = PainEvidence(source_component="muscular_system", description="strain", raw_metric=0.4)
    state = core.intake(PainCategory.OPERATIONAL, evidence)
    assert state is not None
    assert state.occurrence_count == 1
    assert state.severity >= Severity.NOTICE


def test_repeated_evidence_with_same_fingerprint_accumulates_on_one_state():
    core = _activated_core()
    evidence = PainEvidence(
        source_component="muscular_system", description="strain", raw_metric=0.4, fingerprint="fixed-id"
    )
    first = core.intake(PainCategory.OPERATIONAL, evidence)
    second = core.intake(PainCategory.OPERATIONAL, evidence)
    assert first.pain_id == second.pain_id
    assert second.occurrence_count == 2


def test_intake_is_rejected_before_activation():
    core = PainCore()
    evidence = PainEvidence(source_component="x", description="y", raw_metric=0.5)
    assert core.intake(PainCategory.OPERATIONAL, evidence) is None


def test_severe_pain_escalates_through_registered_sink():
    brain = _Sink()
    core = _activated_core(escalation_framework=EscalationFramework(brain_sink=brain))
    evidence = PainEvidence(source_component="threat_monitor", description="threat", raw_metric=0.9)
    core.intake(PainCategory.THREAT, evidence)
    assert len(brain.calls) == 1


def test_report_recovery_reduces_and_eventually_resolves():
    core = _activated_core()
    evidence = PainEvidence(
        source_component="muscular_system", description="strain", raw_metric=0.6, fingerprint="r1"
    )
    state = core.intake(PainCategory.OPERATIONAL, evidence)
    pain_id = state.pain_id

    for _ in range(10):
        state = core.report_recovery(pain_id)
        if state.status == PainStatus.RESOLVED:
            break

    assert state.status == PainStatus.RESOLVED
    assert state.severity == Severity.NONE


def test_decay_idle_states_resolves_untouched_conditions():
    core = _activated_core()
    evidence = PainEvidence(
        source_component="muscular_system", description="strain", raw_metric=0.3, fingerprint="idle-1"
    )
    state = core.intake(PainCategory.OPERATIONAL, evidence)
    state.last_observed -= timedelta(hours=2)

    decayed = core.decay_idle_states(idle_after=timedelta(hours=1))
    assert any(s.pain_id == state.pain_id for s in decayed)


def test_chronic_persistence_escalates_severity_beyond_raw_assessment():
    tracker = PersistenceTracker(chronic_duration=timedelta(hours=1), chronic_occurrence_threshold=2)
    core = _activated_core(persistence_tracker=tracker)
    evidence = PainEvidence(
        source_component="ingestion", description="strain", raw_metric=0.3, fingerprint="chronic-1"
    )
    core.intake(PainCategory.OPERATIONAL, evidence)
    state = core.intake(PainCategory.OPERATIONAL, evidence)

    priority = core.priority_for(state.pain_id)
    assert priority is not None
    assert priority.urgency.value in ("elevated", "urgent", "immediate")
