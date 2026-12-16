from __future__ import annotations

from scheduler.models import ScheduleSignals
from scheduler.policies import (
    BatteryPolicy,
    CPULoadPolicy,
    MaintenanceBacklogPolicy,
    ApplicationSleepingPolicy,
    UserActivePolicy,
    select_schedule_decision,
)


# UserActivePolicy

def test_user_active_policy_suppresses_when_recently_active():
    policy = UserActivePolicy(min_idle_seconds=120)
    recent = policy.evaluate(ScheduleSignals(idle_seconds=10))
    assert recent.should_run is False


def test_user_active_policy_permits_when_idle_long_enough():
    policy = UserActivePolicy(min_idle_seconds=120)
    idle = policy.evaluate(ScheduleSignals(idle_seconds=300))
    assert idle.should_run is True


def test_user_active_policy_boundary_is_inclusive():
    policy = UserActivePolicy(min_idle_seconds=120)
    at_boundary = policy.evaluate(ScheduleSignals(idle_seconds=120))
    assert at_boundary.should_run is True
    just_under = policy.evaluate(ScheduleSignals(idle_seconds=119.9))
    assert just_under.should_run is False


# CPULoadPolicy

def test_cpu_load_policy_suppresses_above_ceiling():
    policy = CPULoadPolicy(max_cpu_percent=70)
    busy = policy.evaluate(ScheduleSignals(cpu_percent=85))
    assert busy.should_run is False


def test_cpu_load_policy_permits_below_ceiling():
    policy = CPULoadPolicy(max_cpu_percent=70)
    idle_cpu = policy.evaluate(ScheduleSignals(cpu_percent=5))
    assert idle_cpu.should_run is True


# BatteryPolicy

def test_battery_policy_none_means_not_applicable_and_permits():
    """The critical case: psutil.sensors_battery() returning None (no
    sensor -- desktop, server, some laptops) must NOT be treated as
    'unknown, suppress to be safe.' Getting this backwards would silently
    disable background research on every non-battery deployment.
    """
    policy = BatteryPolicy(min_battery_percent=20)
    no_sensor = policy.evaluate(ScheduleSignals(battery_percent=None))
    assert no_sensor.should_run is True


def test_battery_policy_suppresses_low_and_unplugged():
    policy = BatteryPolicy(min_battery_percent=20)
    low = policy.evaluate(
        ScheduleSignals(battery_percent=10, battery_plugged=False)
    )
    assert low.should_run is False


def test_battery_policy_permits_low_if_plugged_in():
    policy = BatteryPolicy(min_battery_percent=20)
    low_but_plugged = policy.evaluate(
        ScheduleSignals(battery_percent=10, battery_plugged=True)
    )
    assert low_but_plugged.should_run is True


def test_battery_policy_permits_healthy_unplugged():
    policy = BatteryPolicy(min_battery_percent=20)
    healthy = policy.evaluate(
        ScheduleSignals(battery_percent=80, battery_plugged=False)
    )
    assert healthy.should_run is True


# ApplicationSleepingPolicy

def test_application_sleeping_policy_suppresses_mid_consolidation():
    policy = ApplicationSleepingPolicy()
    sleeping = policy.evaluate(ScheduleSignals(application_sleeping=True))
    assert sleeping.should_run is False


def test_application_sleeping_policy_permits_when_awake():
    policy = ApplicationSleepingPolicy()
    awake = policy.evaluate(ScheduleSignals(application_sleeping=False))
    assert awake.should_run is True


# MaintenanceBacklogPolicy

def test_maintenance_backlog_policy_never_vetoes():
    """This policy raises urgency for ordering/logging only -- it must
    never independently suppress a run, since a backlog of pending topics
    is a reason to run MORE eagerly, not less.
    """
    policy = MaintenanceBacklogPolicy(backlog_ceiling=10)
    empty = policy.evaluate(ScheduleSignals(pending_topic_count=0))
    assert empty.should_run is True
    full = policy.evaluate(ScheduleSignals(pending_topic_count=50))
    assert full.should_run is True
    assert full.urgency > empty.urgency


# select_schedule_decision (arbitration)

def test_select_schedule_decision_any_veto_blocks_regardless_of_urgency():
    """The one inversion this module must never allow: a high-urgency
    'permit' (e.g. huge maintenance backlog) must NOT override even a
    single low-key veto (e.g. user active). Unlike idle_cycle's
    select_highest_urgency, this is an unconditional AND, not a max().
    """
    decisions = [
        UserActivePolicy(min_idle_seconds=120).evaluate(
            ScheduleSignals(idle_seconds=5)          # vetoes
        ),
        MaintenanceBacklogPolicy(backlog_ceiling=10).evaluate(
            ScheduleSignals(pending_topic_count=100)  # urgency=1.0, permits
        ),
    ]
    result = select_schedule_decision(decisions)
    assert result.should_run is False


def test_select_schedule_decision_all_permit_returns_composite():
    decisions = [
        UserActivePolicy(min_idle_seconds=120).evaluate(ScheduleSignals(idle_seconds=300)),
        CPULoadPolicy(max_cpu_percent=70).evaluate(ScheduleSignals(cpu_percent=5)),
        BatteryPolicy().evaluate(ScheduleSignals(battery_percent=None)),
    ]
    result = select_schedule_decision(decisions)
    assert result.should_run is True
    assert result.policy_name == "composite"


def test_select_schedule_decision_empty_list_does_not_run():
    result = select_schedule_decision([])
    assert result.should_run is False


def test_full_default_policy_set_realistic_idle_scenario():
    """Integration-of-policies (still no async, no psutil, no I/O): a
    plausible 'safe to run' snapshot should pass every default policy.
    """
    from scheduler.policies import DEFAULT_POLICIES

    signals = ScheduleSignals(
        idle_seconds=600,
        cpu_percent=8.0,
        battery_percent=None,
        application_sleeping=False,
        pending_topic_count=3,
    )
    decisions = [p.evaluate(signals) for p in DEFAULT_POLICIES]
    result = select_schedule_decision(decisions)
    assert result.should_run is True


def test_full_default_policy_set_realistic_busy_scenario():
    from scheduler.policies import DEFAULT_POLICIES

    signals = ScheduleSignals(
        idle_seconds=3,       # user just typed something
        cpu_percent=90.0,     # also busy
        battery_percent=8.0,
        battery_plugged=False,
        application_sleeping=False,
        pending_topic_count=3,
    )
    decisions = [p.evaluate(signals) for p in DEFAULT_POLICIES]
    result = select_schedule_decision(decisions)
    assert result.should_run is False
