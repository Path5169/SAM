from signals.incidents.diagnostics import PainDiagnostics
from signals.incidents.escalation.records import EscalationRecord
from signals.incidents.models import PainState
from signals.incidents.types import EscalationTarget, PainCategory, Severity


def test_record_state_builds_severity_trend():
    diagnostics = PainDiagnostics()
    state = PainState(pain_id="p1", category=PainCategory.OPERATIONAL, source_component="x", severity=Severity.MILD)
    diagnostics.record_state(state)
    state.severity = Severity.MODERATE
    diagnostics.record_state(state)

    trend = diagnostics.severity_trend("p1")
    assert [s for _, s in trend] == [Severity.MILD, Severity.MODERATE]


def test_record_escalation_appears_in_trace():
    diagnostics = PainDiagnostics()
    record = EscalationRecord(
        pain_id="p1", target=EscalationTarget.BRAIN, severity_at_escalation=Severity.SEVERE, reason="test"
    )
    diagnostics.record_escalation(record)
    assert diagnostics.escalation_trace("p1") == [record]


def test_category_report_counts_states_by_category():
    diagnostics = PainDiagnostics()
    states = [
        PainState(pain_id="a", category=PainCategory.OPERATIONAL, source_component="x"),
        PainState(pain_id="b", category=PainCategory.OPERATIONAL, source_component="x"),
        PainState(pain_id="c", category=PainCategory.THREAT, source_component="x"),
    ]
    report = diagnostics.category_report(states)
    assert report[PainCategory.OPERATIONAL] == 2
    assert report[PainCategory.THREAT] == 1


def test_export_summary_reflects_tracked_state():
    diagnostics = PainDiagnostics()
    state = PainState(pain_id="p1", category=PainCategory.OPERATIONAL, source_component="x")
    diagnostics.record_state(state)
    summary = diagnostics.export_summary()
    assert "p1" in summary["tracked_pain_ids"]
