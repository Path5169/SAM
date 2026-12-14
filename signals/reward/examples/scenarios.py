"""Runnable example scenarios matching the Reward design doc.

Run from the project root with:
    python -m examples.scenarios
"""
from __future__ import annotations

from datetime import timedelta

from signals.reward import (
    InMemoryRewardRepository,
    OutcomeReport,
    RewardAssessmentEngine,
    RewardAwarenessNotification,
    RewardCore,
    RewardDecayEngine,
    RewardGenerator,
    ReinforcementTracker,
    SourceComponent,
)


class PrintingAwarenessSink:
    """Stand-in for the Brain: prints whatever awareness it receives."""

    def on_reward_awareness(self, notification: RewardAwarenessNotification) -> None:
        print(
            f"[Brain awareness] pattern={notification.pattern_key} "
            f"level={notification.level.name} strength={notification.current_strength:.3f}"
        )


def build_core() -> RewardCore:
    assessment_engine = RewardAssessmentEngine()
    generator = RewardGenerator(assessment_engine)
    decay_engine = RewardDecayEngine()
    tracker = ReinforcementTracker(decay_engine)
    repository = InMemoryRewardRepository()
    core = RewardCore(
        generator, tracker, decay_engine, repository,
        awareness_sinks=[PrintingAwarenessSink()],
    )
    core.initialize()
    core.activate()
    return core


def scenario_successful_task(core: RewardCore) -> None:
    print("\n-- Successful Task (Actuation) --")
    core.process_outcome(OutcomeReport(
        source_component=SourceComponent("muscular_system"),
        description="completed scheduled actuation sequence without error",
        category_key="execution",
        raw_strength=1.4,
        evidence_quality=0.9,
        pattern_key="execution:actuation_sequence",
    ))


def scenario_efficient_learning(core: RewardCore) -> None:
    print("\n-- Efficient Learning (Ingestion) --")
    core.process_outcome(OutcomeReport(
        source_component=SourceComponent("ingestion"),
        description="processed new knowledge source with low error rate",
        category_key="learning",
        raw_strength=1.1,
        evidence_quality=0.8,
        pattern_key="learning:low_error_ingestion",
    ))


def scenario_threat_avoidance(core: RewardCore) -> None:
    print("\n-- Threat Avoidance (Threat Monitor) --")
    core.process_outcome(OutcomeReport(
        source_component=SourceComponent("threat_monitor"),
        description="threat mitigated before causing disruption",
        category_key="protection",
        raw_strength=2.0,
        evidence_quality=0.95,
        pattern_key="protection:early_mitigation",
    ))


def scenario_decay(core: RewardCore) -> None:
    print("\n-- Reward Decay --")
    pattern_key = "execution:actuation_sequence"
    entry = core.reinforcement_for(pattern_key)
    if entry is None:
        print("no reinforcement recorded yet for this pattern")
        return

    now_strength = core.projected_strength(pattern_key, at=entry.last_reinforced_at)
    future = entry.last_reinforced_at + timedelta(days=30)
    future_strength = core.projected_strength(pattern_key, at=future)
    print(f"strength right after reinforcement: {now_strength:.4f}")
    print(f"projected strength 30 days later:   {future_strength:.4f}")


if __name__ == "__main__":
    demo_core = build_core()
    scenario_successful_task(demo_core)
    scenario_efficient_learning(demo_core)
    scenario_threat_avoidance(demo_core)
    scenario_decay(demo_core)
    demo_core.shutdown()
