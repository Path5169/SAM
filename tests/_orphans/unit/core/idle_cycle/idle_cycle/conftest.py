"""Shared fixtures: lightweight fakes for every integration port.

These are intentionally simple: they exist to let the Idle Cycle's
own logic be tested in isolation, not to simulate other components in any
real depth.
"""

from __future__ import annotations

# The package lives under core/idle_cycle and is intentionally imported as
# the top-level `idle_cycle` package. When pytest loads this local conftest
# before the repository conftest, core/ is not necessarily on sys.path yet.
# Make this test package independently runnable as promised by its README.
from pathlib import Path as _Path
import sys as _sys

_CORE_ROOT = _Path(__file__).resolve().parents[1].parent
if str(_CORE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_CORE_ROOT))

try:
    import pytest
    _PYTEST = True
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
    _PYTEST = False

from idle_cycle.models import ComponentRecoveryReport


class FakeRecoveryComponent:
    def __init__(self, succeed: bool = True, resource_delta: float = 1.0) -> None:
        self.succeed = succeed
        self.resource_delta = resource_delta
        self.calls: list[str] = []

    def perform_recovery(self, task):
        self.calls.append(task.task_id)
        return ComponentRecoveryReport(
            task_id=task.task_id,
            success=self.succeed,
            detail="ok" if self.succeed else "failed",
            resource_delta=self.resource_delta,
        )


class FakeMaintenanceComponent:
    def __init__(self, succeed: bool = True) -> None:
        self.succeed = succeed
        self.calls: list[str] = []

    def perform_maintenance(self, task) -> bool:
        self.calls.append(task.task_id)
        return self.succeed


class FakeThreatMonitor:
    def __init__(self, all_pass: bool = True) -> None:
        self.all_pass = all_pass

    def run_integrity_verification(self) -> dict[str, bool]:
        return {"core_integrity": self.all_pass, "boundary_integrity": self.all_pass}


class FakeBrain:
    def __init__(self) -> None:
        self.windows: dict[str, list] = {}
        self._counter = 0

    def open_integration_window(self, items) -> str:
        self._counter += 1
        window_id = f"window_{self._counter}"
        self.windows[window_id] = list(items)
        return window_id

    def integration_window_status(self, window_id: str) -> dict[str, bool]:
        return {item.item_id: True for item in self.windows.get(window_id, [])}


class FakeEventBus:
    def __init__(self) -> None:
        self.signals = []

    def emit(self, signal) -> None:
        self.signals.append(signal)


class FakeHealthSupervisor:
    def __init__(self) -> None:
        self.recovery_periods: list[bool] = []

    def current_lifecycle_phase(self) -> str:
        return "ACTIVE"

    def notify_recovery_period(self, active: bool) -> None:
        self.recovery_periods.append(active)


class FakeRegulation:
    def __init__(self, recovery_urgency=0.0, stress_level=0.0, focus_level=0.0) -> None:
        from idle_cycle.models import RegulationModulation

        self._modulation = RegulationModulation(
            recovery_urgency=recovery_urgency, stress_level=stress_level, focus_level=focus_level
        )

    def current_modulation(self):
        return self._modulation


class FakeIncidentSignals:
    def __init__(self, pain_level: float = 0.0, sustained_strain_seconds: float = 0.0) -> None:
        self.pain_level = pain_level
        self.sustained_strain = sustained_strain_seconds

    def current_pain_level(self) -> float:
        return self.pain_level

    def sustained_strain_seconds(self) -> float:
        return self.sustained_strain


class FakeReward:
    def __init__(self, refs: list[str] | None = None) -> None:
        self.refs = refs or []
        self.consolidated: list[str] = []

    def pending_reward_history_refs(self) -> list[str]:
        return list(self.refs)

    def mark_consolidated(self, refs: list[str]) -> None:
        self.consolidated.extend(refs)


class FakeResourceBus:
    def __init__(self) -> None:
        self.summaries: list[dict] = []

    def receive_restoration_summary(self, summary: dict) -> None:
        self.summaries.append(summary)


class FakeIOGateway:
    def __init__(self) -> None:
        self.intensities: list[float] = []

    def set_exchange_intensity(self, intensity: float) -> None:
        self.intensities.append(intensity)


class FakeReflexEngine:
    def __init__(self) -> None:
        self.callback = None

    def register_emergency_wake_callback(self, callback) -> None:
        self.callback = callback


@pytest.fixture
def fake_event_bus() -> FakeEventBus:
    return FakeEventBus()


@pytest.fixture
def fake_health_supervisor() -> FakeHealthSupervisor:
    return FakeHealthSupervisor()


@pytest.fixture
def fake_brain() -> FakeBrain:
    return FakeBrain()
