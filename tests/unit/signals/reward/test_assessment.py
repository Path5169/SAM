import pytest

from signals.reward import LevelThresholds, RewardAssessmentEngine, RewardLevel


def test_zero_strength_yields_none_level(assessment_engine: RewardAssessmentEngine) -> None:
    result = assessment_engine.assess(raw_strength=0.0, evidence_quality=1.0)
    assert result.level is RewardLevel.NONE
    assert result.magnitude == 0.0


def test_high_strength_yields_high_or_exceptional(assessment_engine: RewardAssessmentEngine) -> None:
    result = assessment_engine.assess(raw_strength=3.0, evidence_quality=1.0)
    assert result.level in (RewardLevel.HIGH, RewardLevel.EXCEPTIONAL)
    assert 0.0 <= result.magnitude <= 1.0


def test_negative_raw_strength_raises(assessment_engine: RewardAssessmentEngine) -> None:
    with pytest.raises(ValueError):
        assessment_engine.assess(raw_strength=-1.0, evidence_quality=0.5)


def test_non_increasing_thresholds_raise() -> None:
    with pytest.raises(ValueError):
        LevelThresholds(minor=0.5, moderate=0.4, high=0.6, exceptional=0.8)


def test_low_evidence_quality_lowers_confidence(assessment_engine: RewardAssessmentEngine) -> None:
    high_evidence = assessment_engine.assess(raw_strength=1.0, evidence_quality=1.0)
    low_evidence = assessment_engine.assess(raw_strength=1.0, evidence_quality=0.0)
    assert low_evidence.confidence < high_evidence.confidence
