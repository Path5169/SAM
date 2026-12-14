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
from idle_cycle.exceptions import MaintenanceError
from idle_cycle.maintenance import MaintenanceOrchestrator
from idle_cycle.models import MaintenanceTask, TaskStatus

import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).parent))  # --import-mode=importlib doesn't add this dir to sys.path automatically
from conftest import FakeThreatMonitor, FakeMaintenanceComponent


def test_supervise_without_window_raises():
    orchestrator = MaintenanceOrchestrator()
    with pytest.raises(MaintenanceError):
        orchestrator.supervise()


def test_supervise_completes_registered_tasks():
    orchestrator = MaintenanceOrchestrator()
    tasks = [
        MaintenanceTask(name="integrity_check", target_component="threat_monitor"),
        MaintenanceTask(name="consistency_check", target_component="self_model"),
    ]
    orchestrator.open_window(tasks)
    orchestrator.register_component_port("threat_monitor", FakeMaintenanceComponent(succeed=True))

    orchestrator.supervise()
    statuses = {t.target_component: t.status for t in tasks}
    assert statuses["threat_monitor"] is TaskStatus.COMPLETE
    assert statuses["self_model"] is TaskStatus.PENDING


def test_failed_maintenance_marks_task_failed():
    orchestrator = MaintenanceOrchestrator()
    task = MaintenanceTask(name="integrity_check", target_component="threat_monitor")
    orchestrator.open_window([task])
    orchestrator.register_component_port("threat_monitor", FakeMaintenanceComponent(succeed=False))

    orchestrator.supervise()
    assert task.status is TaskStatus.FAILED


def test_window_completion_ratio_and_close():
    orchestrator = MaintenanceOrchestrator()
    task = MaintenanceTask(name="integrity_check", target_component="threat_monitor")
    window = orchestrator.open_window([task])
    orchestrator.register_component_port("threat_monitor", FakeMaintenanceComponent(succeed=True))
    orchestrator.supervise()
    assert window.completion_ratio == 1.0

    closed = orchestrator.close_window()
    assert closed is window
    assert orchestrator.active_window is None
    assert orchestrator.history == (window,)


def test_completion_summary_counts_statuses():
    orchestrator = MaintenanceOrchestrator()
    tasks = [
        MaintenanceTask(name="a", target_component="threat_monitor"),
        MaintenanceTask(name="b", target_component="threat_monitor"),
    ]
    orchestrator.open_window(tasks)
    orchestrator.register_component_port("threat_monitor", FakeMaintenanceComponent(succeed=True))
    orchestrator.supervise()
    summary = orchestrator.completion_summary()
    assert summary["COMPLETE"] == 2


def test_threat_monitor_adapter_via_core_pattern_all_pass_means_success():
    threat_monitor = FakeThreatMonitor(all_pass=True)
    from idle_cycle.core import _ThreatMonitorMaintenanceAdapter

    adapter = _ThreatMonitorMaintenanceAdapter(threat_monitor)
    task = MaintenanceTask(name="integrity_check", target_component="threat_monitor")
    assert adapter.perform_maintenance(task) is True


def test_threat_monitor_adapter_any_failure_means_failure():
    threat_monitor = FakeThreatMonitor(all_pass=False)
    from idle_cycle.core import _ThreatMonitorMaintenanceAdapter

    adapter = _ThreatMonitorMaintenanceAdapter(threat_monitor)
    task = MaintenanceTask(name="integrity_check", target_component="threat_monitor")
    assert adapter.perform_maintenance(task) is False
