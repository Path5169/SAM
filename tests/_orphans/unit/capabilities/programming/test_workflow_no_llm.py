import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.cortex import ProgrammingCortex


def test_full_loop_known_template_succeeds_and_applies():
    """No model wired in at all -- this proves Layers 1, 2, 4, 5 and the
    orchestration loop work end-to-end right now, using only the
    NullTemplateBackend's small library of known-good templates.
    Uses the uuid template specifically because it's stdlib-only and
    therefore doesn't depend on what happens to be pip-installed in
    whatever environment runs this test (bcrypt, for example, correctly
    FAILS verification in a fresh environment that doesn't have it
    installed -- see the dedicated ModuleNotFoundError test in
    test_verification.py, which is the verifier doing its job, not a bug)."""
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        result = cortex.implement(
            "write a function `def make_id() -> str` that uses uuid",
            apply=True,
        )
        assert result.success, [
            (o.verification.issues if o.verification else None) for o in result.outcomes
        ]
        assert "generated_functions.py" in result.files_changed
        with open(os.path.join(tmp, "generated_functions.py")) as f:
            content = f.read()
        assert "def make_id" in content
        assert "uuid" in content


def test_full_loop_unknown_request_fails_honestly_not_silently():
    """No template matches and no real llm= was passed -- the
    NullTemplateBackend emits a NotImplementedError stub, and
    verification must catch that as a real runtime failure rather than
    reporting false success."""
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        result = cortex.implement(
            "write a function `def reticulate_splines(n: int) -> int` that reticulates n splines",
            apply=True,
        )
        assert not result.success
        assert result.files_changed == []  # nothing should have been written on failure


def test_report_reflects_workflow_history():
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        cortex.implement("write a function `def make_id() -> str` that uses uuid", apply=True)
        report = cortex.report()
        assert report["total_workflows"] == 1
        assert report["success_rate"] == 1.0
        assert report["using_real_llm"] is False


def test_consolidate_does_not_raise_with_no_collaborators_wired():
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        cortex.implement("write a function `def make_id() -> str` that uses uuid", apply=True)
        cortex.consolidate()  # must not raise even though long_term_memory/self_model are None


def test_reasoner_attribute_matches_adapter_expectation():
    """application/composition/adapters/programming.py calls
    self.instance.reasoner.build_project_model('.', []) in on_activate --
    confirm that exact call shape works."""
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        model = cortex.reasoner.build_project_model(tmp, [])
        assert model.root == os.path.abspath(tmp)


def test_engineering_memory_records_decision_and_task_events():
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        cortex.implement("write a function `def make_id() -> str` that uses uuid", apply=True)
        kinds = {e.kind for e in cortex.engineering_memory.history(tmp)}
        assert "decision" in kinds
        assert "task" in kinds
        assert "patch" in kinds
        assert "execution" in kinds


def test_implement_resumes_unfinished_session_instead_of_rerunning_completed_tasks():
    """Simulates a multi-hour-gap resume: a session is started and its
    one task marked complete directly in engineering_memory (as if a
    prior process had already run it), without ever calling implement().
    A second implement() call with the identical request must pick up
    that session and skip re-running the already-completed task."""
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        request = "write a function `def make_id() -> str` that uses uuid"
        model = cortex.repository_engine.get_or_build(tmp, [])
        plan = cortex.planner.plan(request, model)
        session = cortex.engineering_memory.start_session(tmp, plan)
        cortex.engineering_memory.advance_session(
            tmp, session, {"task_id": plan.tasks[0].id, "success": True, "attempts": 1},
        )

        result = cortex.implement(request, apply=True)
        assert result.tasks_total == 1
        assert result.outcomes[0].success
        assert result.outcomes[0].apply.method == "resumed_session"
        # the resumed task must not have been re-executed through the
        # generate/verify loop a second time.
        assert result.outcomes[0].generation is None


def test_implement_records_impact_analysis_and_regression_check_events():
    """Priority 3: every task must get an Architectural Change Plan
    before editing (impact_analysis event) and a plan-vs-reality check
    after (regression_check event), with no manual wiring needed."""
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        cortex.implement("write a function `def make_id() -> str` that uses uuid", apply=True)
        kinds = {e.kind for e in cortex.engineering_memory.history(tmp)}
        assert "impact_analysis" in kinds
        assert "regression_check" in kinds
        impact_events = cortex.engineering_memory.history(tmp, kind="impact_analysis")
        assert impact_events[0].detail["impact"]["api_compatibility"] == "new_symbol"
        regression_events = cortex.engineering_memory.history(tmp, kind="regression_check")
        assert regression_events[0].detail["matches"] is True


class _MissingDependencyThenCleanBackend:
    """First attempt: code that imports a module that genuinely isn't
    installed (a real ModuleNotFoundError, not a simulated one). Second
    attempt: clean stdlib-only code, but ONLY if the recovery strategy
    actually stripped the missing module from the spec it's handed --
    if cortex just retried the identical spec, this would still ask
    for the same fake import and would have to fail again."""

    name = "fake_backend"

    def __init__(self):
        self.calls = 0

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        self.calls += 1
        if "You may import: definitely_not_a_real_module_xyz" in prompt:
            return (
                "def make_id() -> str:\n"
                "    import definitely_not_a_real_module_xyz\n"
                "    return definitely_not_a_real_module_xyz.make()\n"
            )
        return "def make_id() -> str:\n    return 'fixed-by-recovery'\n"


def test_autonomous_recovery_strips_missing_dependency_and_succeeds():
    with tempfile.TemporaryDirectory() as tmp:
        backend = _MissingDependencyThenCleanBackend()
        cortex = ProgrammingCortex(project_root=tmp, llm=backend)
        result = cortex.implement(
            "write a function `def make_id() -> str` that uses definitely_not_a_real_module_xyz",
            apply=True, max_attempts=3,
        )
        assert result.success
        recovery_events = cortex.engineering_memory.history(tmp, kind="recovery")
        assert any(e.detail["root_cause"] == "missing_dependency" and e.detail["success"]
                   for e in recovery_events)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
