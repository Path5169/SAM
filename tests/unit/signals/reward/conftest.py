import pytest

from signals.reward import (
    InMemoryRewardRepository,
    RewardAssessmentEngine,
    RewardCore,
    RewardDecayEngine,
    RewardGenerator,
    ReinforcementTracker,
)


@pytest.fixture
def assessment_engine() -> RewardAssessmentEngine:
    return RewardAssessmentEngine()


@pytest.fixture
def decay_engine() -> RewardDecayEngine:
    return RewardDecayEngine()


@pytest.fixture
def tracker(decay_engine: RewardDecayEngine) -> ReinforcementTracker:
    return ReinforcementTracker(decay_engine)


@pytest.fixture
def generator(assessment_engine: RewardAssessmentEngine) -> RewardGenerator:
    return RewardGenerator(assessment_engine)


@pytest.fixture
def repository() -> InMemoryRewardRepository:
    return InMemoryRewardRepository()


@pytest.fixture
def core(
    generator: RewardGenerator,
    tracker: ReinforcementTracker,
    decay_engine: RewardDecayEngine,
    repository: InMemoryRewardRepository,
) -> RewardCore:
    c = RewardCore(generator, tracker, decay_engine, repository)
    c.initialize()
    c.activate()
    return c
