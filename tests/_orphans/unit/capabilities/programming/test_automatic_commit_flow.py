"""Regression tests for ProgrammingCortex's automatic project commit gate."""
from __future__ import annotations

import tempfile
from pathlib import Path

from programming.cortex import ProgrammingCortex
from programming.architecture_change import ArchitecturalChangePlan, ImpactAnalysis
from programming.types import (
    ApplyResult, Plan, Task, TaskOutcome,
    ValidationReport, IntentKind, FunctionSpec,
    SelfEvaluationReport,
)


class _Session:
    session_id = "session-1"
    plan_tasks = []
    completed_outcomes = []
    next_task_index = 0


class _Memory:
    def find_resumable_session(self, *a, **k): return None
    def start_session(self, root, plan): self.plan_tasks = plan.tasks; return _Session()
    def record_event(self, *a, **k): pass
    def advance_session(self, *a, **k): pass
    def complete_session(self, *a, **k): pass
    def export_summary(self, *a, **k): return None
    def compress(self, *a, **k): pass


class _Arch:
    def build_plan(self, task, model):
        return ArchitecturalChangePlan(task.id, task.target_file, task.kind, ImpactAnalysis())
    def verify_against_reality(self, *a, **k):
        class V:
            matches = True
            discrepancies = []
            def to_dict(self): return {"matches": True}
        return V()


def _evaluation() -> SelfEvaluationReport:
    return SelfEvaluationReport("request", 1, 1, 0, 1, 1, 0, 0.5, 1, 1)


def test_implement_runs_validation_and_self_evaluation_automatically():
    root = Path(tempfile.mkdtemp())
    (root / "main.py").write_text("def existing() -> int:\n    return 1\n")
    pc = ProgrammingCortex(project_root=str(root))
    pc.engineering_memory = _Memory()
    pc.architecture_engine = _Arch()
    calls = []

    spec = FunctionSpec("new_fn", [], "int", "return 1")
    task = Task("task_1_new_fn", "create", spec, "main.py")
    pc.planner.plan = lambda request, model, knowledge=None: Plan(request, IntentKind.ADD_FUNCTION, [task])

    def fake_run_task(task, root, max_attempts, apply):
        (Path(root) / task.target_file).write_text("def existing() -> int:\n    return 1\n\ndef new_fn() -> int:\n    return 1\n")
        return TaskOutcome(task, True, 1, None, None,
                           ApplyResult(True, task.target_file, None, "test"))
    pc._run_task = fake_run_task

    pc.validate_project = lambda **kwargs: (calls.append("validate") or ValidationReport(True, []))
    pc.evaluate_task = lambda result, **kwargs: (calls.append("evaluate") or _evaluation())

    result = pc.implement("add new_fn", project_root=str(root), apply=True)
    assert result.success
    assert calls == ["validate", "evaluate"]
    assert result.self_evaluation is not None


def test_failed_project_validation_rolls_back_applied_change():
    root = Path(tempfile.mkdtemp())
    original = "def existing() -> int:\n    return 1\n"
    (root / "main.py").write_text(original)
    pc = ProgrammingCortex(project_root=str(root))
    pc.engineering_memory = _Memory()
    pc.architecture_engine = _Arch()
    spec = FunctionSpec("new_fn", [], "int", "return 1")
    task = Task("task_1_new_fn", "modify", spec, "main.py")
    pc.planner.plan = lambda request, model, knowledge=None: Plan(request, IntentKind.REFACTOR, [task])

    def fake_run_task(task, root, max_attempts, apply):
        apply_result = pc.hands.write_function(task.target_file, "def new_fn() -> int:\n    return 1\n", root, task_kind="modify")
        return TaskOutcome(task, apply_result.applied, 1, None, None, apply_result)
    pc._run_task = fake_run_task
    pc.validate_project = lambda **kwargs: ValidationReport(False, [])
    pc.evaluate_task = lambda result, **kwargs: _evaluation()

    result = pc.implement("refactor new_fn", project_root=str(root), apply=True)
    assert not result.success
    assert not result.outcomes[0].apply.applied
    assert "rolled back" in (result.outcomes[0].apply.error or "")
    assert (root / "main.py").read_text() == original
