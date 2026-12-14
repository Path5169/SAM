from signals.incidents.models import PainEvidence, PainOccurrence, PainSignal
from signals.incidents.severity_engine import SeverityAssessmentEngine
from signals.incidents.types import PainCategory, Severity


def _signal(raw_intensity: float, with_metric: bool = True) -> PainSignal:
    evidence = PainEvidence(
        source_component="muscular_system",
        description="test",
        raw_metric=raw_intensity if with_metric else None,
    )
    return PainSignal.create(PainCategory.OPERATIONAL, evidence, raw_intensity)


def test_zero_intensity_maps_to_none():
    engine = SeverityAssessmentEngine()
    assessment = engine.assess(_signal(0.0), [])
    assert assessment.severity == Severity.NONE


def test_high_intensity_maps_to_critical():
    engine = SeverityAssessmentEngine()
    assessment = engine.assess(_signal(0.95), [])
    assert assessment.severity == Severity.CRITICAL


def test_moderate_intensity_maps_to_moderate():
    engine = SeverityAssessmentEngine()
    assessment = engine.assess(_signal(0.55), [])
    assert assessment.severity == Severity.MODERATE


def test_quantified_evidence_yields_higher_confidence_than_unquantified():
    engine = SeverityAssessmentEngine()
    quantified = engine.assess(_signal(0.5, with_metric=True), [])
    unquantified = engine.assess(_signal(0.5, with_metric=False), [])
    assert quantified.confidence > unquantified.confidence


def test_history_amplifies_score():
    engine = SeverityAssessmentEngine()
    baseline = engine.assess(_signal(0.5), [])
    history = [PainOccurrence(signal=_signal(0.5), assessment=baseline) for _ in range(5)]
    with_history = engine.assess(_signal(0.5), history)
    assert with_history.score >= baseline.score
