import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.engineering_memory import EngineeringMemoryEngine
from programming.types import FunctionSpec, IntentKind, Plan, Task


def _plan(request="write a function `def foo() -> int`"):
    spec = FunctionSpec(name="foo", args=[], return_type="int", behavior="returns 1")
    task = Task(id="task_1_foo", kind="create", spec=spec, target_file="generated_functions.py")
    return Plan(request=request, intent=IntentKind.ADD_FUNCTION, tasks=[task],
                notes=["heuristic guess"])


def test_record_event_persists_and_reloads_across_engine_instances():
    with tempfile.TemporaryDirectory() as tmp:
        engine = EngineeringMemoryEngine()
        engine.record_event(tmp, "decision", "planned 1 task", importance=0.5)
        engine.record_event(tmp, "mistake", "syntax error", importance=0.6)

        fresh = EngineeringMemoryEngine()
        history = fresh.history(tmp)
        assert [e.kind for e in history] == ["decision", "mistake"]
        assert history[1].summary == "syntax error"


def test_invalid_kind_falls_back_to_execution():
    with tempfile.TemporaryDirectory() as tmp:
        engine = EngineeringMemoryEngine()
        event = engine.record_event(tmp, "not_a_real_kind", "x")
        assert event.kind == "execution"


def test_get_context_preserves_high_importance_events_under_budget():
    with tempfile.TemporaryDirectory() as tmp:
        engine = EngineeringMemoryEngine()
        engine.record_event(tmp, "architectural_rationale", "important decision", importance=0.9)
        for i in range(30):
            engine.record_event(tmp, "task", f"routine task {i}", importance=0.2)
        context = engine.get_context(tmp, budget=5)
        assert any(e.summary == "important decision" for e in context)
        assert len(context) <= 6  # budget + the one always-preserved entry


def test_compress_folds_old_low_importance_events_but_keeps_high_importance():
    with tempfile.TemporaryDirectory() as tmp:
        engine = EngineeringMemoryEngine()
        engine.record_event(tmp, "architectural_rationale", "keep me", importance=0.95)
        for i in range(250):
            engine.record_event(tmp, "task", f"routine {i}", importance=0.1)
        # record_event auto-compresses once the threshold is crossed, so
        # the fold has very likely already happened; history must show it.
        history = engine.history(tmp)
        assert any(e.summary == "keep me" for e in history)
        assert sum(1 for e in history if e.kind == "summary") >= 1
        assert len(history) < 251


def test_session_resume_skips_already_completed_tasks():
    with tempfile.TemporaryDirectory() as tmp:
        engine = EngineeringMemoryEngine()
        plan = _plan()
        session = engine.start_session(tmp, plan)
        engine.advance_session(tmp, session, {"task_id": "task_1_foo", "success": True, "attempts": 1})

        found = engine.find_resumable_session(tmp, plan.request)
        assert found is not None
        assert found.next_task_index == 1
        assert found.remaining_tasks() == []  # only task already completed


def test_find_resumable_session_ignores_completed_sessions():
    with tempfile.TemporaryDirectory() as tmp:
        engine = EngineeringMemoryEngine()
        plan = _plan()
        session = engine.start_session(tmp, plan)
        engine.complete_session(tmp, session, success=True)
        assert engine.find_resumable_session(tmp, plan.request) is None


def test_find_resumable_session_requires_exact_request_match():
    with tempfile.TemporaryDirectory() as tmp:
        engine = EngineeringMemoryEngine()
        plan = _plan()
        engine.start_session(tmp, plan)
        assert engine.find_resumable_session(tmp, "a totally different request") is None


def test_stats_counts_events_by_kind_and_in_progress_sessions():
    with tempfile.TemporaryDirectory() as tmp:
        engine = EngineeringMemoryEngine()
        plan = _plan()
        engine.start_session(tmp, plan)
        engine.record_event(tmp, "task", "did something")
        engine.record_event(tmp, "task", "did something else")
        stats = engine.stats(tmp)
        assert stats["by_kind"]["task"] == 2
        assert stats["sessions_in_progress"] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
