from __future__ import annotations

from idle_cycle.models import RegulationModulation, ApplicationSignals
from idle_cycle.policies import (
    AdaptiveSleepPolicy,
    EmergencyRecoveryPolicy,
    LoadTriggeredSleepPolicy,
    MaintenanceDrivenSleepPolicy,
    ScheduledSleepPolicy,
    select_highest_urgency,
)
from idle_cycle.states import SleepState


def test_scheduled_policy_triggers_after_interval():
    policy = ScheduledSleepPolicy(interval_seconds=100)
    not_due = policy.evaluate(ApplicationSignals(time_awake_seconds=50))
    assert not_due.should_sleep is False

    due = policy.evaluate(ApplicationSignals(time_awake_seconds=150))
    assert due.should_sleep is True
    assert due.target_state is SleepState.RECOVERY_SLEEP


def test_load_triggered_policy_uses_stress_level():
    policy = LoadTriggeredSleepPolicy(stress_threshold=0.7)
    low = policy.evaluate(ApplicationSignals(regulation=RegulationModulation(stress_level=0.3)))
    assert low.should_sleep is False

    high = policy.evaluate(ApplicationSignals(regulation=RegulationModulation(stress_level=0.9)))
    assert high.should_sleep is True
    assert high.urgency == 0.9


def test_emergency_policy_requires_both_pain_and_duration():
    policy = EmergencyRecoveryPolicy(pain_threshold=0.8, sustained_seconds_threshold=30.0)

    pain_only = policy.evaluate(ApplicationSignals(pain_level=0.9, sustained_strain_seconds=5.0))
    assert pain_only.should_sleep is False

    both = policy.evaluate(ApplicationSignals(pain_level=0.9, sustained_strain_seconds=45.0))
    assert both.should_sleep is True
    assert both.target_state is SleepState.RECOVERY_SLEEP
    assert both.urgency == 1.0


def test_maintenance_driven_policy_uses_pending_count():
    policy = MaintenanceDrivenSleepPolicy(pending_threshold=3)
    below = policy.evaluate(ApplicationSignals(pending_maintenance_count=2))
    assert below.should_sleep is False

    at_threshold = policy.evaluate(ApplicationSignals(pending_maintenance_count=3))
    assert at_threshold.should_sleep is True
    assert at_threshold.target_state is SleepState.MAINTENANCE_SLEEP


def test_adaptive_policy_blends_signals():
    policy = AdaptiveSleepPolicy(urgency_threshold=0.5)
    calm = policy.evaluate(ApplicationSignals())
    assert calm.should_sleep is False

    strained = policy.evaluate(
        ApplicationSignals(
            pain_level=0.9,
            regulation=RegulationModulation(recovery_urgency=0.9, stress_level=0.9),
        )
    )
    assert strained.should_sleep is True
    assert strained.target_state is SleepState.RECOVERY_SLEEP


def test_select_highest_urgency_picks_max():
    decisions = [
        ScheduledSleepPolicy(interval_seconds=10).evaluate(ApplicationSignals(time_awake_seconds=11)),
        EmergencyRecoveryPolicy().evaluate(
            ApplicationSignals(pain_level=0.95, sustained_strain_seconds=60.0)
        ),
    ]
    chosen = select_highest_urgency(decisions)
    assert chosen is not None
    assert chosen.policy_name == "emergency_recovery"


def test_select_highest_urgency_returns_none_when_nobody_wants_to_sleep():
    decisions = [ScheduledSleepPolicy(interval_seconds=1000).evaluate(ApplicationSignals(time_awake_seconds=1))]
    assert select_highest_urgency(decisions) is None
