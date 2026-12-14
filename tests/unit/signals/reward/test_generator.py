import pytest

from signals.reward import OutcomeReport, RewardGenerator, SourceComponent


def _report(**overrides) -> OutcomeReport:
    defaults = dict(
        source_component=SourceComponent("muscular_system"),
        description="completed scheduled actuation sequence without error",
        category_key="execution",
        raw_strength=1.4,
        evidence_quality=0.9,
    )
    defaults.update(overrides)
    return OutcomeReport(**defaults)


def test_generates_signal_for_beneficial_outcome(generator: RewardGenerator) -> None:
    signal = generator.generate(_report())
    assert signal is not None
    assert signal.category_key == "execution"
    assert signal.provenance.source_component == "muscular_system"


def test_returns_none_for_negligible_outcome(generator: RewardGenerator) -> None:
    signal = generator.generate(_report(raw_strength=0.0))
    assert signal is None


def test_unknown_category_raises(generator: RewardGenerator) -> None:
    with pytest.raises(ValueError):
        generator.generate(_report(category_key="nonexistent_category"))


def test_pattern_key_stable_for_same_description(generator: RewardGenerator) -> None:
    first = generator.generate(_report(pattern_key=None))
    second = generator.generate(_report(pattern_key=None))
    assert first is not None and second is not None
    assert first.pattern_key == second.pattern_key
