from signals.incidents.escalation.framework import EscalationFramework
from signals.incidents.models import PainState
from signals.incidents.types import EscalationTarget, PainCategory, PainStatus, Severity


class _Sink:
    def __init__(self):
        self.calls = []

    def notify_distress(self, snapshot, reason):
        self.calls.append((snapshot, reason))

    def notify_critical_strain(self, snapshot, reason):
        self.calls.append((snapshot, reason))

    def request_regulatory_adjustment(self, snapshot, reason):
        self.calls.append((snapshot, reason))


def _state(severity: Severity) -> PainState:
    return PainState(pain_id="p1", category=PainCategory.THREAT, source_component="threat_monitor", severity=severity)


def test_mild_pain_only_reaches_diagnostics():
    framework = EscalationFramework()
    records = framework.evaluate_and_dispatch(_state(Severity.MILD))
    targets = {r.target for r in records}
    assert targets == {EscalationTarget.DIAGNOSTICS}


def test_moderate_pain_escalates_to_brain():
    brain = _Sink()
    framework = EscalationFramework(brain_sink=brain)
    records = framework.evaluate_and_dispatch(_state(Severity.MODERATE))
    targets = {r.target for r in records}
    assert EscalationTarget.BRAIN in targets
    assert len(brain.calls) == 1


def test_severe_pain_escalates_to_health_supervisor_and_endocrine():
    health_supervisor, endocrine = _Sink(), _Sink()
    framework = EscalationFramework(health_supervisor_sink=health_supervisor, endocrine_sink=endocrine)
    records = framework.evaluate_and_dispatch(_state(Severity.SEVERE))
    targets = {r.target for r in records}
    assert EscalationTarget.HEART in targets
    assert EscalationTarget.ENDOCRINE in targets


def test_escalation_marks_state_escalated_and_records_history():
    framework = EscalationFramework()
    state = _state(Severity.MODERATE)
    records = framework.evaluate_and_dispatch(state)
    assert state.status == PainStatus.ESCALATED
    assert state.escalation_history == records


def test_unregistered_sink_still_produces_an_undelivered_record():
    framework = EscalationFramework()
    records = framework.evaluate_and_dispatch(_state(Severity.SEVERE))
    health_supervisor_records = [r for r in records if r.target == EscalationTarget.HEART]
    assert len(health_supervisor_records) == 1
    assert health_supervisor_records[0].delivered is False


def test_chronic_low_severity_pain_still_reaches_brain():
    brain = _Sink()
    framework = EscalationFramework(brain_sink=brain)
    records = framework.evaluate_and_dispatch(_state(Severity.MILD), is_chronic=True)
    targets = {r.target for r in records}
    assert EscalationTarget.BRAIN in targets
