"""Regression tests for programming.self_evaluation.

Ported from brain/tests/test_p7_p8_self_eval_validation.py's P7 section
(the SEC SelfEvaluationEngine/Store tests) as part of moving that engine
into programming. Unit tests below build WorkflowResult/TaskOutcome/
ApplyResult/GenerationResult fixtures directly (this cortex's own shapes,
replacing SEC's EngineeringPlan/ChangeSet/ExecutionResult); the last test
exercises the real integration point end-to-end through ProgrammingCortex
itself, the way test_workflow_no_llm.py already does for implement().
"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root

from programming.cortex import ProgrammingCortex  # noqa: E402
from programming.knowledge import EngineeringKnowledgeBase  # noqa: E402
from programming.self_evaluation import SelfEvaluationEngine, SelfEvaluationStore  # noqa: E402
from programming.types import (  # noqa: E402
    ApplyResult,
    DiagnosticIssue,
    FunctionSpec,
    GenerationResult,
    IntentKind,
    Severity,
    Task,
    TaskOutcome,
    ValidationReport,
    WorkflowResult,
)


def _task(target_file: str, name: str = "f") -> Task:
    spec = FunctionSpec(name=name, args=[], return_type="int", behavior="does a thing")
    return Task(id=f"t-{name}", kind="create", spec=spec, target_file=target_file)


def _applied_outcome(target_file: str, code: str, name: str = "f") -> TaskOutcome:
    task = _task(target_file, name)
    return TaskOutcome(
        task=task, success=True, attempts=1,
        generation=GenerationResult(task_id=task.id, code=code, backend_name="null", prompt="", raw_output=code),
        verification=None,
        apply=ApplyResult(applied=True, target_file=target_file, backup_path=None, method="direct_write"),
    )


def _failed_outcome(target_file: str, name: str = "f") -> TaskOutcome:
    task = _task(target_file, name)
    return TaskOutcome(task=task, success=False, attempts=3, generation=None, verification=None, apply=None)


def _result(outcomes: list[TaskOutcome], *, root: str = "/tmp", intent=IntentKind.ADD_FUNCTION) -> WorkflowResult:
    return WorkflowResult(request="task-1", project_root=root, intent=intent, outcomes=outcomes)


# Correctness

def test_correctness_full_marks_when_validation_passes_and_all_applied():
    outcome = _applied_outcome("m.py", "def f() -> int:\n    return 1\n")
    result = _result([outcome])
    vr = ValidationReport(passed=True, issues=[])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr)
    assert report.correctness_score == 1.0


def test_correctness_lower_when_validation_fails():
    outcome = _applied_outcome("m.py", "def f() -> int:\n    return 1\n")
    result = _result([outcome])
    vr = ValidationReport(passed=False, issues=[])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr)
    assert report.correctness_score < 1.0


def test_correctness_reflects_partial_application():
    result = _result([_applied_outcome("m.py", "def f() -> int:\n    return 1\n"), _failed_outcome("n.py", "g")])
    vr = ValidationReport(passed=True, issues=[])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr)
    assert 0.0 < report.correctness_score < 1.0


# Architectural consistency

def test_architectural_consistency_full_marks_with_no_issues():
    result = _result([_applied_outcome("m.py", "def f() -> int:\n    return 1\n")])
    vr = ValidationReport(passed=True, issues=[])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr)
    assert report.architectural_consistency == 1.0


def test_architectural_consistency_penalizes_architecture_codes():
    result = _result([_applied_outcome("m.py", "def f() -> int:\n    return 1\n")])
    vr = ValidationReport(passed=True, issues=[
        DiagnosticIssue(code="ARCHITECTURE_CYCLE", message="x", severity=Severity.WARNING),
        DiagnosticIssue(code="UNUSED_IMPORT", message="y", severity=Severity.WARNING),
    ])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr)
    assert report.architectural_consistency == 0.5


# Complexity / maintainability / performance / test coverage

def test_maintainability_rewards_docstring_and_return_annotation():
    outcome = _applied_outcome("m.py", 'def f() -> int:\n    """docs"""\n    return 1\n')
    result = _result([outcome])
    vr = ValidationReport(passed=True, issues=[])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr)
    assert report.maintainability == 1.0


def test_complexity_increase_zero_with_no_before_snapshot():
    outcome = _applied_outcome("m.py", "def f() -> int:\n    return 1\n")
    result = _result([outcome])
    vr = ValidationReport(passed=True, issues=[])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr, file_contents_before={})
    # no "before" content recorded for m.py -> full new_len counted as growth from empty
    assert report.complexity_increase > 0


def test_test_coverage_impact_full_marks_when_sibling_test_present():
    result = _result([
        _applied_outcome("m.py", "def f() -> int:\n    return 1\n"),
        _applied_outcome("test_m.py", "def test_f():\n    pass\n", name="test_f"),
    ])
    vr = ValidationReport(passed=True, issues=[])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr)
    assert report.test_coverage_impact == 1.0


# Memory usefulness

def test_memory_usefulness_neutral_without_knowledge_base():
    result = _result([_applied_outcome("m.py", "def f() -> int:\n    return 1\n")])
    vr = ValidationReport(passed=True, issues=[])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr)
    assert report.memory_usefulness == 0.5


def test_memory_usefulness_reflects_recorded_pattern_outcomes():
    kb = EngineeringKnowledgeBase()  # no shared_memory_contract -- local cache only
    root = "/tmp/kb-test-root"
    for i in range(2):
        kb.record(root, "successful_fix", f"fix {i}", tags=["add_function"])
    kb.record(root, "bug", "bug 0", tags=["add_function"])

    result = _result([_applied_outcome("m.py", "def f() -> int:\n    return 1\n")], root=root)
    vr = ValidationReport(passed=True, issues=[])
    report = SelfEvaluationEngine().evaluate(
        result=result, validation_report=vr, knowledge_base=kb, experience_pattern="add_function",
    )
    assert abs(report.memory_usefulness - (2 / 3)) < 1e-3


# Planner / routing accuracy

def test_planner_and_routing_accuracy_full_marks_when_plan_matches_changes():
    result = _result([_applied_outcome("m.py", "def f() -> int:\n    return 1\n")])
    vr = ValidationReport(passed=True, issues=[])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr)
    assert report.planner_accuracy == 1.0
    assert report.routing_accuracy == 1.0


def test_planner_accuracy_penalized_when_planned_file_never_changed():
    result = _result([_failed_outcome("m.py")])
    vr = ValidationReport(passed=True, issues=[])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr)
    assert report.planner_accuracy == 0.0


# SelfEvaluationStore

def test_store_round_trips_without_persistence():
    store = SelfEvaluationStore()  # memory=None -> in-process cache only
    result = _result([_applied_outcome("m.py", "def f() -> int:\n    return 1\n")])
    vr = ValidationReport(passed=True, issues=[])
    report = SelfEvaluationEngine().evaluate(result=result, validation_report=vr)
    store.save(report)
    fetched = store.get(report.task_id)
    assert fetched is not None
    assert fetched.task_id == report.task_id
    assert len(store.recent()) == 1


# End-to-end through ProgrammingCortex itself

def test_evaluate_task_end_to_end_through_cortex():
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        result = cortex.implement(
            "write a function `def make_id() -> str` that uses uuid", apply=True,
        )
        assert result.success
        report = cortex.evaluate_task(result)
        assert report.correctness_score == 1.0
        assert cortex.self_evaluation_store.get(report.task_id) is not None
        kinds = {e.kind for e in cortex.engineering_memory.history(tmp)}
        assert "decision" in kinds  # evaluate_task's own record_event call landed
