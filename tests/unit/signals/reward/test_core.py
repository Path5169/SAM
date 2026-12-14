import pytest

from signals.reward import (
    InMemoryRewardRepository,
    LifecycleState,
    OutcomeReport,
    RewardAwarenessNotification,
    RewardCore,
    RewardDecayEngine,
    RewardGenerator,
    ReinforcementTracker,
    SourceComponent,
)


def _build_core(
    generator: RewardGenerator,
    tracker: ReinforcementTracker,
    decay_engine: RewardDecayEngine,
    *,
    awareness_sinks=(),
) -> RewardCore:
    return RewardCore(
        generator,
        tracker,
        decay_engine,
        InMemoryRewardRepository(),
        awareness_sinks=awareness_sinks,
    )


def _execution_report() -> OutcomeReport:
    return OutcomeReport(
        source_component=SourceComponent("muscular_system"),
        description="completed scheduled actuation sequence without error",
        category_key="execution",
        raw_strength=1.4,
        evidence_quality=0.9,
        pattern_key="execution:actuation",
    )


def test_lifecycle_transitions(
    generator: RewardGenerator, tracker: ReinforcementTracker, decay_engine: RewardDecayEngine
) -> None:
    fresh_core = _build_core(generator, tracker, decay_engine)
    assert fresh_core.state is LifecycleState.DORMANT

    fresh_core.initialize()
    assert fresh_core.state is LifecycleState.INITIALIZED

    fresh_core.activate()
    assert fresh_core.state is LifecycleState.ACTIVE

    fresh_core.suspend()
    assert fresh_core.state is LifecycleState.SUSPENDED

    fresh_core.resume()
    assert fresh_core.state is LifecycleState.ACTIVE

    fresh_core.shutdown()
    assert fresh_core.state is LifecycleState.SHUTDOWN


def test_cannot_activate_before_initialize(
    generator: RewardGenerator, tracker: ReinforcementTracker, decay_engine: RewardDecayEngine
) -> None:
    fresh_core = _build_core(generator, tracker, decay_engine)
    with pytest.raises(RuntimeError):
        fresh_core.activate()


def test_outcomes_ignored_when_not_active(
    generator: RewardGenerator, tracker: ReinforcementTracker, decay_engine: RewardDecayEngine
) -> None:
    fresh_core = _build_core(generator, tracker, decay_engine)
    fresh_core.initialize()
    result = fresh_core.process_outcome(_execution_report())
    assert result is None


def test_awareness_sink_notified(
    generator: RewardGenerator, tracker: ReinforcementTracker, decay_engine: RewardDecayEngine
) -> None:
    received: list[RewardAwarenessNotification] = []

    class RecordingSink:
        def on_reward_awareness(self, notification: RewardAwarenessNotification) -> None:
            received.append(notification)

    fresh_core = _build_core(generator, tracker, decay_engine, awareness_sinks=[RecordingSink()])
    fresh_core.initialize()
    fresh_core.activate()
    fresh_core.process_outcome(_execution_report())

    assert len(received) == 1
    assert received[0].pattern_key == "execution:actuation"
