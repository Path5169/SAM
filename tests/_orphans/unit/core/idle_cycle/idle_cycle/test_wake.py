from __future__ import annotations

try:
    import pytest
except ImportError:
    import os as _os, sys as _sys
    _here = _os.path.abspath(_os.path.dirname(__file__))
    _root = _here
    while _root != _os.path.dirname(_root):
        if _os.path.exists(_os.path.join(_root, "_pytest_compat.py")):
            break
        _root = _os.path.dirname(_root)
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from _pytest_compat import pytest_stub as pytest  # type: ignore[assignment]
from idle_cycle.exceptions import WakeNotReadyError
from idle_cycle.signals import SleepSignalType
from idle_cycle.wake import WakeCoordinator

import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).parent))  # --import-mode=importlib doesn't add this dir to sys.path automatically
from conftest import FakeEventBus, FakeIOGateway


def test_complete_wake_with_no_checks_succeeds():
    coordinator = WakeCoordinator()
    report = coordinator.complete_wake()
    assert report.all_ready is True


def test_complete_wake_blocked_by_failing_check():
    coordinator = WakeCoordinator()
    coordinator.register_readiness_check("actuation", lambda: False)
    with pytest.raises(WakeNotReadyError) as excinfo:
        coordinator.complete_wake()
    assert "actuation" in str(excinfo.value)


def test_complete_wake_without_requiring_readiness_does_not_raise():
    coordinator = WakeCoordinator()
    coordinator.register_readiness_check("actuation", lambda: False)
    report = coordinator.complete_wake(require_readiness=False)
    assert report.all_ready is False


def test_readiness_check_exception_counts_as_not_ready():
    coordinator = WakeCoordinator()

    def boom():
        raise RuntimeError("component unavailable")

    coordinator.register_readiness_check("brain", boom)
    report = coordinator.evaluate_readiness()
    assert report.all_ready is False
    assert "component unavailable" in report.checks[0].detail


def test_complete_wake_restores_io_gateway_intensity():
    io_gateway = FakeIOGateway()
    coordinator = WakeCoordinator(io_gateway=io_gateway)
    coordinator.complete_wake()
    assert io_gateway.intensities == [1.0]


def test_signals_emitted_through_event_bus():
    event_bus = FakeEventBus()
    coordinator = WakeCoordinator(event_bus=event_bus)
    coordinator.begin_wake("test reason")
    coordinator.complete_wake()
    types_emitted = [s.signal_type for s in event_bus.signals]
    assert types_emitted == [SleepSignalType.WAKE_STARTED, SleepSignalType.WAKE_COMPLETE]


def test_emergency_wake_emits_signal_and_restores_io_gateway():
    event_bus = FakeEventBus()
    io_gateway = FakeIOGateway()
    coordinator = WakeCoordinator(event_bus=event_bus, io_gateway=io_gateway)
    coordinator.emergency_wake("critical signal")
    assert event_bus.signals[0].signal_type is SleepSignalType.EMERGENCY_WAKE
    assert io_gateway.intensities == [1.0]
