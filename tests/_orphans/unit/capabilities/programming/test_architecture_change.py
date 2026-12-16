import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.architecture_change import ArchitecturalChangeEngine
from programming.reasoner import CodeReasoner
from programming.repository_model import RepositoryUnderstandingEngine
from programming.types import FunctionSpec, Task


def _write(tmp, rel, content):
    full = os.path.join(tmp, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as f:
        f.write(content)


def _engine_and_model(tmp):
    repo_engine = RepositoryUnderstandingEngine(CodeReasoner())
    model = repo_engine.get_or_build(tmp)
    return ArchitecturalChangeEngine(repo_engine), repo_engine, model


def test_new_function_is_low_risk_and_new_symbol():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def existing():\n    pass\n")
        engine, _, model = _engine_and_model(tmp)
        spec = FunctionSpec(name="brand_new", args=[], return_type="int", behavior="x")
        task = Task(id="t1", kind="create", spec=spec, target_file="m.py")
        plan = engine.build_plan(task, model)
        assert plan.impact.api_compatibility == "new_symbol"
        assert plan.impact.risk_level == "low"
        assert plan.impact.potential_regressions == []
        assert plan.impact.files_affected == ["m.py"]


def test_modifying_a_called_function_lists_callers_as_potential_regressions():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py",
               "def helper():\n    return 1\n\n"
               "def caller_one():\n    return helper()\n\n"
               "def caller_two():\n    return helper()\n")
        engine, _, model = _engine_and_model(tmp)
        spec = FunctionSpec(name="helper", args=[], return_type="int", behavior="x")
        task = Task(id="t1", kind="modify", spec=spec, target_file="m.py")
        plan = engine.build_plan(task, model)
        assert "m.caller_one" in plan.impact.potential_regressions
        assert "m.caller_two" in plan.impact.potential_regressions
        assert plan.impact.risk_level == "medium"


def test_signature_change_dropping_params_is_backward_incompatible_and_high_risk():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def f(a, b):\n    return a + b\n\ndef caller():\n    return f(1, 2)\n")
        engine, _, model = _engine_and_model(tmp)
        spec = FunctionSpec(name="f", args=[("a", "int")], return_type="int", behavior="x")
        task = Task(id="t1", kind="modify", spec=spec, target_file="m.py")
        plan = engine.build_plan(task, model)
        assert plan.impact.backward_compatible is False
        assert plan.impact.risk_level == "high"
        assert plan.impact.compatibility_notes


def test_compatible_signature_change_stays_backward_compatible():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def f(a):\n    return a\n")
        engine, _, model = _engine_and_model(tmp)
        # adding an extra parameter after the existing one preserves the
        # original call shape -- should not be flagged incompatible.
        spec = FunctionSpec(name="f", args=[("a", "int"), ("b", "int")], return_type="int", behavior="x")
        task = Task(id="t1", kind="modify", spec=spec, target_file="m.py")
        plan = engine.build_plan(task, model)
        assert plan.impact.backward_compatible is True


def test_public_function_modification_flagged_as_public_api():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def public_fn():\n    pass\n")
        engine, _, model = _engine_and_model(tmp)
        spec = FunctionSpec(name="public_fn", args=[], return_type="Any", behavior="x")
        task = Task(id="t1", kind="modify", spec=spec, target_file="m.py")
        plan = engine.build_plan(task, model)
        assert plan.impact.api_compatibility == "public"


def test_test_files_referencing_symbol_are_listed_as_affected():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def target():\n    return 1\n")
        _write(tmp, "tests/test_m.py", "from m import target\n\ndef test_target():\n    return target()\n")
        engine, _, model = _engine_and_model(tmp)
        spec = FunctionSpec(name="target", args=[], return_type="int", behavior="x")
        task = Task(id="t1", kind="modify", spec=spec, target_file="m.py")
        plan = engine.build_plan(task, model)
        assert "tests/test_m.py" in plan.impact.tests_affected


def test_verify_against_reality_matches_when_nothing_unexpected_changed():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def f():\n    return 1\n")
        engine, repo_engine, model = _engine_and_model(tmp)
        spec = FunctionSpec(name="f", args=[], return_type="int", behavior="x")
        task = Task(id="t1", kind="modify", spec=spec, target_file="m.py")
        plan = engine.build_plan(task, model)
        result = engine.verify_against_reality(plan, tmp, applied=True)
        assert result.matches
        assert result.discrepancies == []


def test_verify_against_reality_flags_disappeared_caller():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def helper():\n    return 1\n\ndef caller():\n    return helper()\n")
        engine, repo_engine, model = _engine_and_model(tmp)
        spec = FunctionSpec(name="helper", args=[], return_type="int", behavior="x")
        task = Task(id="t1", kind="modify", spec=spec, target_file="m.py")
        plan = engine.build_plan(task, model)
        # simulate the patch having silently deleted `caller` rather than
        # just changing `helper` (i.e. the plan's prediction was right,
        # but reality diverged from what an honest change should do).
        _write(tmp, "m.py", "def helper():\n    return 1\n")
        result = engine.verify_against_reality(plan, tmp, applied=True)
        assert not result.matches
        assert any("caller" in d for d in result.discrepancies)


def test_verify_against_reality_is_noop_when_not_applied():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def f():\n    return 1\n")
        engine, repo_engine, model = _engine_and_model(tmp)
        spec = FunctionSpec(name="f", args=[], return_type="int", behavior="x")
        task = Task(id="t1", kind="modify", spec=spec, target_file="m.py")
        plan = engine.build_plan(task, model)
        result = engine.verify_against_reality(plan, tmp, applied=False)
        assert result.matches
        assert result.actual_files_changed == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
