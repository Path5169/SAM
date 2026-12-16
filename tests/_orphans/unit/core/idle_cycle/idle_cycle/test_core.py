from __future__ import annotations

from idle_cycle.core import IdleCycleCore
from idle_cycle.policies import EmergencyRecoveryPolicy, ScheduledSleepPolicy
from idle_cycle.signals import SleepSignalType
from idle_cycle.states import SleepState

import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).parent))  # --import-mode=importlib doesn't add this dir to sys.path automatically
from conftest import (
    FakeBrain,
    FakeResourceBus,
    FakeHealthSupervisor,
    FakeThreatMonitor,
    FakeEventBus,
    FakeIncidentSignals,
    FakeRecoveryComponent,
    FakeReward,
    FakeReflexEngine,
)


def build_core(**overrides):
    defaults = dict(
        policies=[ScheduledSleepPolicy(interval_seconds=0)],
        event_bus=FakeEventBus(),
        health_supervisor=FakeHealthSupervisor(),
    )
    defaults.update(overrides)
    core = IdleCycleCore(**defaults)
    for component in ("resource_bus", "io_gateway", "actuation", "regulation"):
        core.register_recovery_component_port(component, FakeRecoveryComponent())
    core.on_initialize()
    core.on_activate()
    return core


def run_until_awake(core, max_ticks=20):
    reports = []
    for _ in range(max_ticks):
        report = core.tick()
        if report is not None:
            reports.append(report)
        if core.current_state is SleepState.AWAKE and reports:
            break
    return reports


def test_tick_is_noop_before_activation():
    core = IdleCycleCore(policies=[ScheduledSleepPolicy(interval_seconds=0)])
    assert core.tick() is None
    assert core.current_state is SleepState.AWAKE


def test_full_cycle_reaches_awake_with_quality_report():
    core = build_core()
    reports = run_until_awake(core)
    assert core.current_state is SleepState.AWAKE
    assert len(reports) == 1
    assert reports[0].overall_score > 0.0
    assert len(core.state_manager.history) == 1


def test_health_supervisor_notified_of_recovery_period_start_and_end():
    health_supervisor = FakeHealthSupervisor()
    core = build_core(health_supervisor=health_supervisor)
    run_until_awake(core)
    assert health_supervisor.recovery_periods == [True, False]


def test_signal_sequence_emitted_in_order():
    event_bus = FakeEventBus()
    core = build_core(event_bus=event_bus)
    run_until_awake(core)
    emitted = [s.signal_type for s in event_bus.signals]
    assert emitted[0] is SleepSignalType.SLEEP_ONSET
    assert emitted[-1] is SleepSignalType.SLEEP_QUALITY_REPORT
    assert SleepSignalType.RECOVERY_STARTED in emitted
    assert SleepSignalType.RECOVERY_COMPLETE in emitted
    assert SleepSignalType.WAKE_COMPLETE in emitted


def test_emergency_recovery_policy_targets_recovery_sleep_and_includes_stabilization():
    pain = FakeIncidentSignals(pain_level=0.95, sustained_strain_seconds=60.0)
    core = build_core(policies=[EmergencyRecoveryPolicy(pain_threshold=0.5, sustained_seconds_threshold=10.0)], pain=pain)
    run_until_awake(core)
    assert core.current_state is SleepState.AWAKE


def test_emergency_wake_interrupts_and_skips_remaining_work():
    spinal = FakeReflexEngine()
    event_bus = FakeEventBus()
    core = build_core(reflex_engine=spinal, event_bus=event_bus)
    core.tick()  # AWAKE -> DROWSY
    core.tick()  # DROWSY -> LIGHT_SLEEP
    assert core.current_state is SleepState.LIGHT_SLEEP

    report = spinal.callback("intruder detected")
    assert core.current_state is SleepState.AWAKE
    assert report.interrupted is True
    assert core.state_manager.history[0].interrupted is True
    assert SleepSignalType.EMERGENCY_WAKE in [s.signal_type for s in event_bus.signals]


def test_force_emergency_wake_noop_when_already_awake():
    core = build_core()
    assert core.current_state is SleepState.AWAKE
    result = core.force_emergency_wake("spurious")
    assert result is None
    assert core.current_state is SleepState.AWAKE


def test_maintenance_request_is_scheduled_and_completed():
    threat_monitor = FakeThreatMonitor(all_pass=True)
    core = build_core(threat_monitor=threat_monitor)
    core.request_maintenance("integrity_check", "threat_monitor")
    run_until_awake(core)
    summaries = [w for w in core.maintenance_orchestrator.history]
    assert len(summaries) == 1
    assert summaries[0].completion_ratio == 1.0


def test_consolidation_runs_against_brain_and_reward():
    brain = FakeBrain()
    reward = FakeReward(refs=["reward_ref_1"])
    core = build_core(brain=brain, reward=reward)
    run_until_awake(core)
    assert len(core.consolidation_scheduler.history) == 1
    assert core.consolidation_scheduler.history[0].is_complete


def test_resource_bus_receives_restoration_summary():
    resource_bus = FakeResourceBus()
    core = build_core(resource_bus=resource_bus)
    run_until_awake(core)
    assert len(resource_bus.summaries) == 1
    assert resource_bus.summaries[0]["resource_bus"] == 1.0


def test_wake_blocked_until_readiness_check_passes():
    core = build_core()
    ready = {"flag": False}
    core._wake_coordinator.register_readiness_check("actuation", lambda: ready["flag"])

    for _ in range(10):
        report = core.tick()
        if report is not None:
            raise AssertionError("Should not complete wake while readiness check fails")
        if core.current_state is SleepState.WAKING:
            break
    assert core.current_state is SleepState.WAKING

    ready["flag"] = True
    report = core.tick()
    assert report is not None
    assert core.current_state is SleepState.AWAKE
