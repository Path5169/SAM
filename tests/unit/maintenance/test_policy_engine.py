from datetime import timedelta

from maintenance.policy_engine import (
    CapacityBasedPolicy,
    CleanupPolicyEngine,
    EventTriggeredPolicy,
    PolicyContext,
    SleepTriggeredPolicy,
    TimeBasedPolicy,
)
from maintenance.types import CleanupTriggerType

from .conftest import utc_now


def context(**overrides):
    base = dict(
        trigger=CleanupTriggerType.MANUAL,
        now=utc_now(),
        waste_backlog_size=0,
        capacity_used_ratio=0.0,
        sleep_window_open=False,
        last_run_at=None,
    )
    base.update(overrides)
    return PolicyContext(**base)


def test_time_based_policy_fires_when_interval_elapsed():
    engine = CleanupPolicyEngine()
    engine.register_policy(TimeBasedPolicy("nightly", minimum_interval=timedelta(hours=1)))

    result = engine.evaluate(
        context(
            trigger=CleanupTriggerType.TIME_BASED,
            last_run_at=utc_now() - timedelta(hours=2),
        )
    )

    assert result.should_run is True
    assert "nightly" in result.triggered_by


def test_capacity_based_policy_requires_threshold():
    engine = CleanupPolicyEngine()
    engine.register_policy(CapacityBasedPolicy("capacity_guard", capacity_threshold=0.9))

    below = engine.evaluate(
        context(trigger=CleanupTriggerType.CAPACITY_BASED, capacity_used_ratio=0.5)
    )
    above = engine.evaluate(
        context(trigger=CleanupTriggerType.CAPACITY_BASED, capacity_used_ratio=0.95)
    )

    assert below.should_run is False
    assert above.should_run is True


def test_sleep_triggered_policy_requires_open_window():
    engine = CleanupPolicyEngine()
    engine.register_policy(SleepTriggeredPolicy("deep_clean"))

    closed = engine.evaluate(
        context(trigger=CleanupTriggerType.SLEEP_TRIGGERED, sleep_window_open=False)
    )
    open_ = engine.evaluate(
        context(trigger=CleanupTriggerType.SLEEP_TRIGGERED, sleep_window_open=True)
    )

    assert closed.should_run is False
    assert open_.should_run is True


def test_event_triggered_policy_respects_minimum_backlog():
    engine = CleanupPolicyEngine()
    engine.register_policy(EventTriggeredPolicy("backlog_guard", minimum_backlog=5))

    result = engine.evaluate(
        context(trigger=CleanupTriggerType.EVENT_TRIGGERED, waste_backlog_size=2)
    )

    assert result.should_run is False


def test_no_matching_policy_means_no_run():
    engine = CleanupPolicyEngine()

    result = engine.evaluate(context())

    assert result.should_run is False
