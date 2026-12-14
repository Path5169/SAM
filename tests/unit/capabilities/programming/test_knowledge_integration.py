import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.cortex import ProgrammingCortex
from programming.knowledge import KNOWLEDGE_KINDS


def test_successful_fix_recorded_as_knowledge():
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        cortex.implement(
            "fix a bug, write a function `def make_id() -> str` that uses uuid", apply=True,
        )
        items = cortex.knowledge_base.retrieve(tmp, "make_id", kinds=["successful_fix"], limit=5)
        assert items, cortex.knowledge_base.stats(tmp)


def test_planner_decision_recorded_exactly_once_not_duplicated():
    """planner_decision used to be recorded in *both* engineering_memory
    (as a "decision" event) and knowledge_base (as a "planner_decision"
    item) -- the same moment, logged twice, in two components. Removed the
    knowledge_base copy as pure duplication; engineering_memory's event
    log is the one place this now lives."""
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        cortex.implement("write a function `def make_id() -> str` that uses uuid", apply=True)

        decisions = cortex.engineering_memory.history(tmp, kind="decision")
        assert decisions, "the planning decision should still be logged as an event"

        assert "planner_decision" not in KNOWLEDGE_KINDS
        stats = cortex.knowledge_base.stats(tmp)
        assert "planner_decision" not in stats["by_kind"]


def test_coding_style_profiled_once_per_repo():
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "existing.py"), "w") as f:
            f.write("def snake_case_one():\n    pass\n\ndef snake_case_two():\n    pass\n")
        cortex = ProgrammingCortex(project_root=tmp)
        cortex.implement("write a function `def make_id() -> str` that uses uuid", apply=True)
        stats_after_first = cortex.knowledge_base.stats(tmp)
        assert stats_after_first["by_kind"].get("coding_style") == 1

        cortex.implement("write a function `def another_fn() -> str` that uses uuid", apply=True)
        stats_after_second = cortex.knowledge_base.stats(tmp)
        # profiling is idempotent -- a second implement() call on the
        # same root must not duplicate the coding_style item.
        assert stats_after_second["by_kind"].get("coding_style") == 1


class _MissingDependencyThenCleanBackend:
    name = "fake_backend"

    def __init__(self):
        self.calls = 0

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        self.calls += 1
        import re
        m = re.search(r"Signature: def (\w+)\(\)", prompt)
        fn_name = m.group(1) if m else "make_id"
        if "You may import: definitely_not_a_real_module_xyz" in prompt:
            return (
                f"def {fn_name}() -> str:\n"
                "    import definitely_not_a_real_module_xyz\n"
                "    return definitely_not_a_real_module_xyz.make()\n"
            )
        return f"def {fn_name}() -> str:\n    return 'fixed-by-recovery'\n"


def test_dependency_pitfall_recorded_and_avoided_in_a_later_plan():
    """First implement() call discovers (via Priority 4 recovery) that
    definitely_not_a_real_module_xyz isn't installed, and Priority 6
    must capture that as a dependency_pitfall knowledge item. A second,
    unrelated request that also asks to use the same missing module
    must have it proactively stripped by the planner *before*
    generation even runs, instead of re-discovering the same failure
    through another full recover loop."""
    with tempfile.TemporaryDirectory() as tmp:
        backend = _MissingDependencyThenCleanBackend()
        cortex = ProgrammingCortex(project_root=tmp, llm=backend)
        first = cortex.implement(
            "write a function `def make_id() -> str` that uses definitely_not_a_real_module_xyz",
            apply=True, max_attempts=3,
        )
        assert first.success

        pitfalls = cortex.knowledge_base.retrieve(
            tmp, "definitely_not_a_real_module_xyz", kinds=["dependency_pitfall"], limit=5,
        )
        assert pitfalls
        assert pitfalls[0].detail["missing_module"] == "definitely_not_a_real_module_xyz"

        calls_before_second = backend.calls
        second = cortex.implement(
            "write a function `def make_other_id() -> str` that uses definitely_not_a_real_module_xyz",
            apply=True, max_attempts=3,
        )
        assert second.success
        # the planner stripped the known-bad import before the first
        # generation attempt, so the bad-import prompt branch is never
        # hit on the second call -- exactly one generate() call needed.
        assert backend.calls - calls_before_second == 1

        decisions = cortex.engineering_memory.history(tmp, kind="architectural_rationale")
        assert any("dependency pitfall" in e.summary for e in decisions)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
