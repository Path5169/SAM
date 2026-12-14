from maintenance.core import MaintenanceCore
from maintenance.policy_engine import ManualPolicy, SleepTriggeredPolicy
from maintenance.types import CleanupTriggerType

from .conftest import (
    FakePainSignalSource,
    FakeSignalEmitter,
    FakeSleepWindowProvider,
    FakeWasteSource,
    make_candidate,
)


def test_cleanup_cycle_requires_active_lifecycle():
    core = MaintenanceCore()
    core.register_policy(ManualPolicy("manual"))
    core.register_waste_source(FakeWasteSource("brain", [make_candidate("a")]))

    assert core.run_cleanup_cycle(CleanupTriggerType.MANUAL) is None

    core.on_initialize()
    core.on_activate()

    report = core.run_cleanup_cycle(CleanupTriggerType.MANUAL)
    assert report is not None


def test_cleanup_cycle_emits_signals():
    emitter = FakeSignalEmitter()
    core = MaintenanceCore(signal_emitter=emitter)
    core.register_policy(ManualPolicy("manual"))
    core.register_waste_source(FakeWasteSource("brain", [make_candidate("a")]))
    core.on_initialize()
    core.on_activate()

    core.run_cleanup_cycle(CleanupTriggerType.MANUAL)

    signal_types = [s.signal_type.name for s in emitter.signals]
    assert "CLEANUP_CYCLE_STARTED" in signal_types
    assert "CLEANUP_CYCLE_COMPLETED" in signal_types


def test_sleep_cleanup_only_runs_when_sleep_provides_open_window():
    provider = FakeSleepWindowProvider(open_=False)
    core = MaintenanceCore(sleep_window_provider=provider)
    core.register_policy(SleepTriggeredPolicy("deep_clean"))
    core.on_initialize()
    core.on_activate()

    assert core.run_sleep_cleanup() is None

    provider.open_ = True
    report = core.run_sleep_cleanup()
    assert report is not None


def test_observe_pain_signals_returns_count_without_managing_pain():
    pain_source = FakePainSignalSource(ids=["p1", "p2"])
    core = MaintenanceCore(pain_signal_source=pain_source)

    assert core.observe_pain_signals() == 2


def test_diagnostics_report_reflects_activity():
    core = MaintenanceCore()
    core.register_policy(ManualPolicy("manual"))
    core.register_waste_source(FakeWasteSource("brain", [make_candidate("a")]))
    core.on_initialize()
    core.on_activate()
    core.run_cleanup_cycle(CleanupTriggerType.MANUAL)

    report = core.diagnostics_report()
    assert report.waste_report["total_processed"] >= 1
