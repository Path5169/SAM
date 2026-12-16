import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.planner import Planner, DEFAULT_TARGET_FILE
from programming.reasoner import CodeReasoner
from programming.types import ProjectModel


def test_plan_extracts_explicit_signature():
    planner = Planner(CodeReasoner())
    model = ProjectModel(root="/tmp/doesnotexist")
    plan = planner.plan(
        "write a function `def hash_password(plain: str) -> str` that uses bcrypt to hash it",
        model,
    )
    assert len(plan.tasks) == 1
    task = plan.tasks[0]
    assert task.spec.name == "hash_password"
    assert task.spec.args == [("plain", "str")]
    assert task.spec.return_type == "str"
    assert "bcrypt" in task.spec.allowed_imports
    assert task.target_file == DEFAULT_TARGET_FILE
    assert task.kind == "create"


def test_plan_falls_back_to_named_function_without_explicit_signature():
    planner = Planner(CodeReasoner())
    model = ProjectModel(root="/tmp/doesnotexist")
    plan = planner.plan("add a function called make_id that returns a uuid", model)
    assert len(plan.tasks) == 1
    assert plan.tasks[0].spec.name == "make_id"


def test_plan_splits_multiple_requests():
    planner = Planner(CodeReasoner())
    model = ProjectModel(root="/tmp/doesnotexist")
    plan = planner.plan(
        "write a function called foo that returns 1, and write a function called bar that returns 2",
        model,
    )
    names = sorted(t.spec.name for t in plan.tasks)
    assert names == ["bar", "foo"]


def test_plan_detects_existing_function_as_modify():
    planner = Planner(CodeReasoner())
    reasoner = planner.reasoner
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "m.py"), "w") as f:
            f.write("def known(): pass\n")
        model = reasoner.build_project_model(tmp)
        plan = planner.plan("add a function called known", model)
        assert plan.tasks[0].kind == "modify"
        assert plan.tasks[0].target_file == "m.py"


def test_plan_bare_call_targets_existing_function_for_fix_bug():
    """Regression test for the 2026-07-01 fix: 'fix the bug in add()' must
    target the real existing function, not invent a new one named after
    leftover prose words ('fix_bug_in_in')."""
    planner = Planner(CodeReasoner())
    reasoner = planner.reasoner
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "calc.py"), "w") as f:
            f.write("def add(a, b):\n    return a - b\n")
        model = reasoner.build_project_model(tmp)
        plan = planner.plan(
            "Fix the bug in add() in calc.py so it returns the correct sum instead of subtracting",
            model,
        )
        assert len(plan.tasks) == 1
        task = plan.tasks[0]
        assert task.spec.name == "add"
        assert task.kind == "modify"
        assert task.target_file == "calc.py"


def test_plan_bare_call_not_used_for_add_function_intent():
    """Guard test: a bare call mentioned only as an example/reference inside
    an ADD_FUNCTION request ('similar to parse_json()') must NOT hijack the
    target -- the heuristic is FIX_BUG/REFACTOR-only by design."""
    planner = Planner(CodeReasoner())
    model = ProjectModel(root="/tmp/doesnotexist")
    plan = planner.plan("write a function similar to parse_json() but for YAML", model)
    assert plan.tasks[0].spec.name != "parse_json"
    assert plan.tasks[0].kind == "create"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
