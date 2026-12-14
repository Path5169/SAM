import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.engineering_memory import EngineeringMemoryEngine
from programming.recovery import RecoveryEngine, classify_root_cause
from programming.types import FunctionSpec, Task, VerificationIssue


def _task(allowed_imports=None):
    spec = FunctionSpec(name="f", args=[], return_type="str", behavior="x",
                         allowed_imports=allowed_imports or [])
    return Task(id="t1", kind="create", spec=spec, target_file="m.py")


def test_classify_root_cause_missing_dependency():
    issues = [VerificationIssue(kind="runtime", message="ModuleNotFoundError: No module named 'frobnicate'")]
    assert classify_root_cause(issues) == "missing_dependency"


def test_classify_root_cause_import_violation():
    issues = [VerificationIssue(kind="import_violation", message="x")]
    assert classify_root_cause(issues) == "import_discipline"


def test_classify_root_cause_syntax():
    issues = [VerificationIssue(kind="syntax", message="x")]
    assert classify_root_cause(issues) == "malformed_output"


def test_classify_root_cause_empty_is_unknown():
    assert classify_root_cause([]) == "unknown"


def test_diagnose_extracts_missing_module():
    with tempfile.TemporaryDirectory() as _:
        engine = RecoveryEngine(EngineeringMemoryEngine())
        task = _task(allowed_imports=["frobnicate"])
        issues = [VerificationIssue(kind="runtime",
                                     message="ModuleNotFoundError: No module named 'frobnicate'")]
        diagnosis = engine.diagnose(task, issues)
        assert diagnosis.root_cause == "missing_dependency"
        assert diagnosis.detail["missing_module"] == "frobnicate"


def test_apply_strategy_removes_missing_module_from_allowed_imports():
    with tempfile.TemporaryDirectory() as tmp:
        engine = RecoveryEngine(EngineeringMemoryEngine())
        task = _task(allowed_imports=["frobnicate", "json"])
        issues = [VerificationIssue(kind="runtime",
                                     message="ModuleNotFoundError: No module named 'frobnicate'")]
        diagnosis = engine.diagnose(task, issues)
        plan = engine.plan_recovery(tmp, task, diagnosis, attempt=1, max_attempts=3)
        assert plan.strategy == "avoid_missing_dependency"
        assert "frobnicate" not in plan.spec_to_use.allowed_imports
        assert "json" in plan.spec_to_use.allowed_imports


def test_confidence_starts_neutral_with_no_history():
    with tempfile.TemporaryDirectory() as tmp:
        engine = RecoveryEngine(EngineeringMemoryEngine())
        confidence, samples = engine.estimate_confidence(tmp, "spec_mismatch", "retry_with_signature_hint")
        assert samples == 0
        assert confidence == 0.5


def test_repeated_failures_reduce_confidence_for_same_strategy():
    with tempfile.TemporaryDirectory() as tmp:
        memory = EngineeringMemoryEngine()
        engine = RecoveryEngine(memory)
        task = _task()
        issues = [VerificationIssue(kind="signature", message="x")]
        diagnosis = engine.diagnose(task, issues)
        for _ in range(4):
            engine.record_outcome(tmp, diagnosis, "retry_with_signature_hint", success=False)
        confidence, samples = engine.estimate_confidence(tmp, "spec_mismatch", "retry_with_signature_hint")
        assert samples == 4
        assert confidence == 0.0


def test_plan_recovery_aborts_early_once_strategy_proven_unreliable():
    with tempfile.TemporaryDirectory() as tmp:
        memory = EngineeringMemoryEngine()
        engine = RecoveryEngine(memory)
        task = _task()
        issues = [VerificationIssue(kind="signature", message="x")]
        diagnosis = engine.diagnose(task, issues)
        for _ in range(4):
            engine.record_outcome(tmp, diagnosis, "retry_with_signature_hint", success=False)

        plan = engine.plan_recovery(tmp, task, diagnosis, attempt=1, max_attempts=5)
        assert plan.abort is True


def test_plan_recovery_never_aborts_on_the_final_attempt():
    with tempfile.TemporaryDirectory() as tmp:
        memory = EngineeringMemoryEngine()
        engine = RecoveryEngine(memory)
        task = _task()
        issues = [VerificationIssue(kind="signature", message="x")]
        diagnosis = engine.diagnose(task, issues)
        for _ in range(4):
            engine.record_outcome(tmp, diagnosis, "retry_with_signature_hint", success=False)

        plan = engine.plan_recovery(tmp, task, diagnosis, attempt=3, max_attempts=3)
        assert plan.abort is False


def test_plan_recovery_does_not_abort_with_too_little_history():
    with tempfile.TemporaryDirectory() as tmp:
        memory = EngineeringMemoryEngine()
        engine = RecoveryEngine(memory)
        task = _task()
        issues = [VerificationIssue(kind="signature", message="x")]
        diagnosis = engine.diagnose(task, issues)
        engine.record_outcome(tmp, diagnosis, "retry_with_signature_hint", success=False)

        plan = engine.plan_recovery(tmp, task, diagnosis, attempt=1, max_attempts=5)
        assert plan.abort is False  # only one prior sample -- not enough to trust


def test_record_outcome_pushes_successful_recovery_to_long_term_memory():
    class _LTM:
        def __init__(self):
            self.stored = []

        def store(self, payload):
            self.stored.append(payload)

    with tempfile.TemporaryDirectory() as tmp:
        memory = EngineeringMemoryEngine()
        engine = RecoveryEngine(memory)
        task = _task()
        issues = [VerificationIssue(kind="signature", message="x")]
        diagnosis = engine.diagnose(task, issues)
        ltm = _LTM()
        engine.record_outcome(tmp, diagnosis, "retry_with_signature_hint", success=True, long_term_memory=ltm)
        assert len(ltm.stored) == 1
        assert ltm.stored[0]["kind"] == "programming.recovery"
        assert ltm.stored[0]["root_cause"] == "spec_mismatch"


def test_record_outcome_does_not_push_failed_recovery_to_long_term_memory():
    class _LTM:
        def __init__(self):
            self.stored = []

        def store(self, payload):
            self.stored.append(payload)

    with tempfile.TemporaryDirectory() as tmp:
        memory = EngineeringMemoryEngine()
        engine = RecoveryEngine(memory)
        task = _task()
        issues = [VerificationIssue(kind="signature", message="x")]
        diagnosis = engine.diagnose(task, issues)
        ltm = _LTM()
        engine.record_outcome(tmp, diagnosis, "retry_with_signature_hint", success=False, long_term_memory=ltm)
        assert ltm.stored == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
