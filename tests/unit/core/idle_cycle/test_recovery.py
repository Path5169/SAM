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
from idle_cycle.exceptions import RecoveryNotScheduledError
from idle_cycle.models import TaskStatus
from idle_cycle.recovery import RecoveryCoordinator

import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).parent))  # --import-mode=importlib doesn't add this dir to sys.path automatically
from conftest import FakeRecoveryComponent


def test_build_plan_includes_standard_tasks():
    coordinator = RecoveryCoordinator()
    plan = coordinator.build_plan(urgency=0.5)
    target_components = {t.target_component for t in plan.tasks}
    assert target_components == {"resource_bus", "io_gateway", "actuation"}


def test_build_plan_adds_stabilization_task_when_strain_present():
    coordinator = RecoveryCoordinator()
    plan = coordinator.build_plan(urgency=0.9, strain_present=True)
    target_components = {t.target_component for t in plan.tasks}
    assert "regulation" in target_components


def test_dispatch_without_active_plan_raises():
    coordinator = RecoveryCoordinator()
    with pytest.raises(RecoveryNotScheduledError):
        coordinator.dispatch_pending_tasks()


def test_dispatch_completes_tasks_with_registered_ports():
    coordinator = RecoveryCoordinator()
    plan = coordinator.build_plan(urgency=0.5)
    coordinator.schedule(plan)
    for component in ("resource_bus", "io_gateway", "actuation"):
        coordinator.register_component_port(component, FakeRecoveryComponent())

    coordinator.dispatch_pending_tasks()
    assert plan.is_complete
    assert all(t.status is TaskStatus.COMPLETE for t in plan.tasks)


def test_dispatch_leaves_unregistered_component_tasks_pending():
    coordinator = RecoveryCoordinator()
    plan = coordinator.build_plan(urgency=0.5)
    coordinator.schedule(plan)
    coordinator.register_component_port("resource_bus", FakeRecoveryComponent())

    coordinator.dispatch_pending_tasks()
    assert not plan.is_complete
    statuses = {t.target_component: t.status for t in plan.tasks}
    assert statuses["resource_bus"] is TaskStatus.COMPLETE
    assert statuses["io_gateway"] is TaskStatus.PENDING


def test_failed_recovery_marks_task_failed():
    coordinator = RecoveryCoordinator()
    plan = coordinator.build_plan(urgency=0.5)
    coordinator.schedule(plan)
    for component in ("resource_bus", "io_gateway", "actuation"):
        coordinator.register_component_port(component, FakeRecoveryComponent(succeed=False))

    coordinator.dispatch_pending_tasks()
    assert all(t.status is TaskStatus.FAILED for t in plan.tasks)
    assert plan.is_complete is False


def test_restoration_summary_reflects_completed_components():
    coordinator = RecoveryCoordinator()
    plan = coordinator.build_plan(urgency=0.5)
    coordinator.schedule(plan)
    coordinator.register_component_port("resource_bus", FakeRecoveryComponent())
    coordinator.dispatch_pending_tasks()

    summary = coordinator.restoration_summary()
    assert summary["resource_bus"] == 1.0
    assert summary["io_gateway"] == 0.0


def test_close_active_plan_moves_to_history():
    coordinator = RecoveryCoordinator()
    plan = coordinator.build_plan(urgency=0.5)
    coordinator.schedule(plan)
    closed = coordinator.close_active_plan()
    assert closed is plan
    assert coordinator.active_plan is None
    assert coordinator.history == (plan,)
