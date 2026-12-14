from signals.incidents.models import PainEvidence
from signals.incidents.signal_generator import PainSignalGenerator
from signals.incidents.types import PainCategory


def test_quantified_evidence_uses_raw_metric_as_intensity():
    generator = PainSignalGenerator()
    evidence = PainEvidence(source_component="muscular_system", description="strain", raw_metric=0.7)

    signal = generator.generate(PainCategory.OPERATIONAL, evidence)

    assert signal.raw_intensity == 0.7
    assert signal.category == PainCategory.OPERATIONAL
    assert signal.evidence is evidence


def test_unquantified_evidence_still_produces_a_nonzero_signal():
    generator = PainSignalGenerator()
    evidence = PainEvidence(source_component="perception", description="unclear distress")

    signal = generator.generate(PainCategory.STRUCTURAL, evidence)

    assert 0.0 < signal.raw_intensity < 1.0


def test_intensity_is_clamped_to_unit_range():
    generator = PainSignalGenerator()
    evidence = PainEvidence(source_component="x", description="y", raw_metric=5.0)

    signal = generator.generate(PainCategory.RESOURCE, evidence)

    assert signal.raw_intensity == 1.0
