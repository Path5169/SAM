"""Tests for MemoryContractForProgrammingCortex's restart-recovery fallback.

Runnable two ways, same standalone/pytest convention as the other integration tests:
  pytest application/composition/tests/test_memory_contract_for_programming.py
  python3 application/composition/tests/test_memory_contract_for_programming.py
"""
from __future__ import annotations

import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_INTEGRATION_ROOT = os.path.dirname(_HERE)               # .../application/composition
_INTEGRATION_PARENT = os.path.dirname(_INTEGRATION_ROOT)  # .../integration
_REPO_ROOT = os.path.dirname(_INTEGRATION_PARENT)         # repo root
# "memory" and "brain" both resolve directly from _REPO_ROOT now --
# memory was relocated to top-level memory/ in an earlier pass,
# and brain was relocated out of components/sam_brain_v2 in this pass
# (biological-metaphor dissolution). The old components/memory path
# below was already stale before this edit; fixed as part of touching
# this file rather than left to compound further.
for p in (_INTEGRATION_PARENT, _REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from memory import MemoryCore  # noqa: E402
from application.composition.cross_links_cortices import MemoryContractForProgrammingCortex  # noqa: E402


def test_retrieve_survives_restart() -> None:
    """A fresh MemoryContractForProgrammingCortex (i.e. after a real process restart)
    must still be able to answer retrieve() for something an earlier
    process stored, by falling back to the durable MemoryCore mirror
    instead of only ever checking its own empty in-process dict."""
    db_path = os.path.join(tempfile.mkdtemp(), "programming_test.db")

    mc1 = MemoryCore(db_path=db_path)
    mc1.initialize()
    adapter1 = MemoryContractForProgrammingCortex(mc1)
    adapter1.store(
        "programming.evolution_tracker",
        "repo:/my/project",
        {"snapshots": 3},
        tags=["evolution"],
    )
    assert adapter1.retrieve(
        "programming.evolution_tracker", "repo:/my/project"
    ) is not None
    mc1.shutdown()

    # Fresh adapter + fresh MemoryCore instance, same db file: simulates SAM
    # restarting. The in-process dict is empty; only the fallback saves us.
    mc2 = MemoryCore(db_path=db_path)
    mc2.initialize()
    adapter2 = MemoryContractForProgrammingCortex(mc2)
    restored = adapter2.retrieve(
        "programming.evolution_tracker", "repo:/my/project"
    )
    assert restored is not None
    mc2.shutdown()


def test_query_survives_restart() -> None:
    db_path = os.path.join(tempfile.mkdtemp(), "programming_test.db")

    mc1 = MemoryCore(db_path=db_path)
    mc1.initialize()
    adapter1 = MemoryContractForProgrammingCortex(mc1)
    adapter1.store("programming.experience", "fix:race_condition", "used a lock", tags=["bugfix"])
    mc1.shutdown()

    mc2 = MemoryCore(db_path=db_path)
    mc2.initialize()
    adapter2 = MemoryContractForProgrammingCortex(mc2)
    results = adapter2.query("programming.experience")
    assert len(results) >= 1
    mc2.shutdown()


def test_experience_record_survives_restart_with_full_fidelity() -> None:
    """Not just 'something' comes back: the real ExperienceRecord type,
    with every field intact, including the enum."""
    from programming.experience import ExperienceStore
    from programming.experience import ExperienceRecord, OutcomeType

    db_path = os.path.join(tempfile.mkdtemp(), "exp.db")

    mc1 = MemoryCore(db_path=db_path)
    mc1.initialize()
    store1 = ExperienceStore(MemoryContractForProgrammingCortex(mc1))
    store1.save(ExperienceRecord(
        record_id="fix-001", pattern="race_condition_lock", context="asyncio",
        outcome=OutcomeType.SUCCESS, confidence=0.8, occurrences=3,
    ))
    mc1.shutdown()

    mc2 = MemoryCore(db_path=db_path)
    mc2.initialize()
    store2 = ExperienceStore(MemoryContractForProgrammingCortex(mc2))
    restored = store2.get("fix-001")
    assert isinstance(restored, ExperienceRecord)
    assert restored.pattern == "race_condition_lock"
    assert restored.confidence == 0.8
    assert restored.occurrences == 3
    assert restored.outcome == OutcomeType.SUCCESS
    mc2.shutdown()


def test_store_rejects_unserializable_values_immediately() -> None:
    """A value that is neither JSON-safe nor implements to_memory() must
    fail loudly at write time, not silently degrade to str(value)."""
    mc = MemoryCore(db_path=os.path.join(tempfile.mkdtemp(), "reject.db"))
    mc.initialize()
    adapter = MemoryContractForProgrammingCortex(mc)

    class NotSerializable:
        pass

    try:
        adapter.store("test.ns", "k", NotSerializable(), tags=[])
        assert False, "expected a TypeError"
    except TypeError:
        pass
    mc.shutdown()


def test_self_evaluation_report_survives_restart() -> None:
    """SelfEvaluationReport must serialize via to_memory() and reload as a SelfEvaluationReport."""
    from capabilities.programming.self_evaluation import SelfEvaluationStore
    from capabilities.programming.types import SelfEvaluationReport

    db_path = os.path.join(tempfile.mkdtemp(), "eval_persist.db")
    mc1 = MemoryCore(db_path=db_path)
    mc1.initialize()
    store1 = SelfEvaluationStore(MemoryContractForProgrammingCortex(mc1))
    store1.save(SelfEvaluationReport(
        task_id="eval-001",
        correctness_score=0.9,
        architectural_consistency=0.85,
        complexity_increase=0.1,
        maintainability=0.8,
        test_coverage_impact=0.5,
        performance_impact=0.0,
        memory_usefulness=0.75,
        planner_accuracy=0.88,
        routing_accuracy=0.95,
    ))
    mc1.shutdown()

    mc2 = MemoryCore(db_path=db_path)
    mc2.initialize()
    store2 = SelfEvaluationStore(MemoryContractForProgrammingCortex(mc2))
    restored = store2.get("eval-001")
    assert isinstance(restored, SelfEvaluationReport)
    assert restored.task_id == "eval-001"
    assert restored.correctness_score == 0.9
    assert restored.routing_accuracy == 0.95
    mc2.shutdown()


if __name__ == "__main__":
    test_retrieve_survives_restart()
    test_query_survives_restart()
    test_experience_record_survives_restart_with_full_fidelity()
    test_store_rejects_unserializable_values_immediately()
    test_self_evaluation_report_survives_restart()
    print("All tests passed.")
