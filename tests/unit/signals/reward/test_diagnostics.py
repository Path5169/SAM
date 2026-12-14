from signals.reward import (
    InMemoryRewardRepository,
    OutcomeReport,
    RewardCore,
    RewardDecayEngine,
    RewardDiagnostics,
    ReinforcementTracker,
    SourceComponent,
)


def test_success_report_reflects_processed_outcomes(
    core: RewardCore,
    tracker: ReinforcementTracker,
    repository: InMemoryRewardRepository,
    decay_engine: RewardDecayEngine,
) -> None:
    core.process_outcome(OutcomeReport(
        source_component=SourceComponent("muscular_system"),
        description="completed scheduled actuation sequence without error",
        category_key="execution",
        raw_strength=1.4,
        evidence_quality=0.9,
        pattern_key="execution:actuation",
    ))
    core.process_outcome(OutcomeReport(
        source_component=SourceComponent("ingestion"),
        description="processed new knowledge source with low error rate",
        category_key="learning",
        raw_strength=1.1,
        evidence_quality=0.8,
        pattern_key="learning:ingestion",
    ))

    diagnostics = RewardDiagnostics(tracker, repository, decay_engine)
    report = diagnostics.success_report()

    assert report.total_signals == 2
    assert report.total_patterns == 2
    assert {key for key, _ in report.top_patterns} == {"execution:actuation", "learning:ingestion"}


def test_category_distribution_correct(
    core: RewardCore,
    tracker: ReinforcementTracker,
    repository: InMemoryRewardRepository,
    decay_engine: RewardDecayEngine,
) -> None:
    core.process_outcome(OutcomeReport(
        source_component=SourceComponent("threat_monitor"),
        description="threat mitigated before causing disruption",
        category_key="protection",
        raw_strength=2.0,
        evidence_quality=0.95,
        pattern_key="protection:early_mitigation",
    ))

    diagnostics = RewardDiagnostics(tracker, repository, decay_engine)
    distribution = diagnostics.distribution_by_category()

    assert "protection" in distribution
    assert distribution["protection"].signal_count == 1
    assert distribution["protection"].label == "Protection Reward"
