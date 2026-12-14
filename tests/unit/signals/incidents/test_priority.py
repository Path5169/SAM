from signals.incidents.models import PainState
from signals.incidents.priority import PriorityInfluenceLayer
from signals.incidents.types import PainCategory, Severity, UrgencyLevel


def _state(severity: Severity) -> PainState:
    return PainState(pain_id="p1", category=PainCategory.STRUCTURAL, source_component="x", severity=severity)


def test_critical_severity_yields_immediate_urgency():
    layer = PriorityInfluenceLayer()
    rec = layer.recommend(_state(Severity.CRITICAL))
    assert rec.urgency == UrgencyLevel.IMMEDIATE


def test_none_severity_yields_routine_urgency():
    layer = PriorityInfluenceLayer()
    rec = layer.recommend(_state(Severity.NONE))
    assert rec.urgency == UrgencyLevel.ROUTINE


def test_chronic_flag_elevates_otherwise_routine_pain():
    layer = PriorityInfluenceLayer()
    rec = layer.recommend(_state(Severity.MILD), is_chronic=True)
    assert rec.urgency == UrgencyLevel.ELEVATED
