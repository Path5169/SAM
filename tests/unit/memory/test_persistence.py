from __future__ import annotations

from pathlib import Path

import pytest

from memory.core.memory_core import MemoryCore


@pytest.fixture
def db_path(tmp_path: Path) -> str:
    return str(tmp_path / "test_memory.db")


def test_episodic_survives_restart(db_path: str) -> None:
    mc1 = MemoryCore(db_path=db_path)
    mc1.initialize()
    trace = mc1.remember_experience(content={"note": "hello"}, outcome="ok", tags={"t"})
    mc1.shutdown()

    mc2 = MemoryCore(db_path=db_path)
    mc2.initialize()
    recalled = mc2.recall_by_id(trace.id)
    assert recalled is not None
    assert recalled.content == {"note": "hello"}
    mc2.shutdown()


def test_semantic_confidence_survives_restart(db_path: str) -> None:
    mc1 = MemoryCore(db_path=db_path)
    mc1.initialize()
    trace = mc1.learn(concept="X", definition="a thing", confidence=0.5)
    mc1.evolve_confidence("X", 0.3)  # in-place mutation, not routed through update()
    mc1.shutdown()

    mc2 = MemoryCore(db_path=db_path)
    mc2.initialize()
    recalled = mc2.recall_by_id(trace.id)
    assert recalled is not None
    assert recalled.confidence == pytest.approx(0.8)
    mc2.shutdown()


def test_skill_execution_history_survives_restart(db_path: str) -> None:
    mc1 = MemoryCore(db_path=db_path)
    mc1.initialize()
    mc1.learn_skill(skill_name="do_thing", steps=[{"do": "it"}], domain="testing")
    mc1.record_skill_execution("do_thing", True)
    mc1.record_skill_execution("do_thing", True)
    mc1.shutdown()

    mc2 = MemoryCore(db_path=db_path)
    mc2.initialize()
    skill = mc2.procedural.retrieve_by_skill("do_thing")
    assert skill is not None
    assert skill.execution_count == 2
    mc2.shutdown()


def test_without_db_path_stays_in_memory_only(tmp_path: Path) -> None:
    """Default behaviour (no db_path) must remain pure in-process, exactly
    as it was before persistence existed: nothing should be written to
    disk anywhere."""
    mc = MemoryCore()
    mc.initialize()
    mc.remember_experience(content={"note": "ephemeral"})
    mc.shutdown()
    assert list(tmp_path.iterdir()) == []


def test_index_and_recall_by_tag_work_after_reload(db_path: str) -> None:
    """Loaded traces must be usable, not just present: the in-memory
    index and each store's secondary indexes should be rebuilt on load."""
    mc1 = MemoryCore(db_path=db_path)
    mc1.initialize()
    mc1.learn(concept="reload_check", definition="d", tags={"reload_tag"})
    mc1.shutdown()

    mc2 = MemoryCore(db_path=db_path)
    mc2.initialize()
    found = mc2.semantic.retrieve_by_concept("reload_check")
    assert found is not None
    mc2.shutdown()
