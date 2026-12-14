from __future__ import annotations

import pytest

from memory.core.memory_core import MemoryCore
from memory.core.models import (
    MemoryType,
    RecallQuery,
    RelationType,
    SalienceLevel,
)
from memory.core.events import MemoryEvent, MemoryEventType


@pytest.fixture
def core() -> MemoryCore:
    c = MemoryCore()
    c.initialize()
    return c



# Lifecycle


def test_initialize_makes_core_active() -> None:
    c = MemoryCore()
    c.initialize()
    assert c.is_active is True


def test_suspend_and_resume() -> None:
    c = MemoryCore()
    c.initialize()
    c.suspend()
    assert c.is_active is False
    c.resume()
    assert c.is_active is True


def test_suspend_clears_working_memory(core: MemoryCore) -> None:
    core.push_to_working_memory({"thought": "x"})
    core.suspend()
    assert core.get_working_memory() == []


def test_shutdown(core: MemoryCore) -> None:
    core.shutdown()
    assert core.is_active is False



# Episodic


def test_remember_experience(core: MemoryCore) -> None:
    trace = core.remember_experience(
        content={"event": "first boot"},
        participants=["operator"],
        outcome="success",
    )
    assert trace.id is not None
    assert trace.memory_type == MemoryType.EPISODIC


def test_close_episode(core: MemoryCore) -> None:
    trace = core.remember_experience(content={"task": "running"})
    ok = core.close_episode(trace.id, outcome="completed")
    assert ok is True
    assert trace.outcome == "completed"
    assert trace.episode_end is not None


def test_pain_encode_via_remember(core: MemoryCore) -> None:
    trace = core.remember_experience(content={"event": "error"}, pain_signal=0.9)
    assert trace.pain_signal == 0.9
    assert trace.salience == SalienceLevel.HIGH


def test_reward_reinforce_via_remember(core: MemoryCore) -> None:
    trace = core.remember_experience(content={"event": "success"}, reward_signal=0.8)
    assert trace.reward_signal > 0



# Semantic


def test_learn_concept(core: MemoryCore) -> None:
    trace = core.learn(concept="entropy", definition="Measure of disorder")
    assert trace.concept == "entropy"
    assert trace.memory_type == MemoryType.SEMANTIC
    # Learning a semantic concept must not create an episodic trace (store isolation)
    assert core.episodic.count() == 0


def test_relate_concepts(core: MemoryCore) -> None:
    core.learn(concept="neuron")
    core.learn(concept="axon")
    ok = core.relate_concepts("neuron", "axon", "has_part")
    assert ok is True


def test_evolve_confidence(core: MemoryCore) -> None:
    core.learn(concept="theory_x", confidence=0.5)
    core.evolve_confidence("theory_x", 0.2)
    trace = core.semantic.retrieve_by_concept("theory_x")
    assert trace is not None
    assert trace.confidence > 0.5



# Procedural


def test_learn_skill(core: MemoryCore) -> None:
    trace = core.learn_skill(
        skill_name="parse_json",
        steps=[{"action": "json.loads", "input": "$text"}],
        domain="data_processing",
    )
    assert trace.skill_name == "parse_json"
    assert trace.memory_type == MemoryType.PROCEDURAL


def test_record_skill_execution(core: MemoryCore) -> None:
    core.learn_skill("compress_file", steps=[{"action": "gzip"}])
    ok = core.record_skill_execution("compress_file", success=True)
    assert ok is True
    trace = core.procedural.retrieve_by_skill("compress_file")
    assert trace is not None
    assert trace.execution_count == 1



# Working memory


def test_push_and_get_working_memory(core: MemoryCore) -> None:
    slot = core.push_to_working_memory({"active_thought": "parsing"}, label="parser")
    active = core.get_working_memory()
    assert any(s.id == slot.id for s in active)


def test_clear_working_memory(core: MemoryCore) -> None:
    core.push_to_working_memory({"a": 1})
    core.push_to_working_memory({"b": 2})
    removed = core.clear_working_memory()
    assert removed == 2
    assert core.get_working_memory() == []



# Recall


def test_recall_returns_stored_experience(core: MemoryCore) -> None:
    core.remember_experience(content={"text": "team meeting"}, tags={"meeting", "team"})
    results = core.recall(RecallQuery(tags={"meeting"}))
    assert len(results) > 0


def test_recall_by_id(core: MemoryCore) -> None:
    trace = core.remember_experience(content={"event": "unique event"})
    found = core.recall_by_id(trace.id)
    assert found is not None
    assert found.id == trace.id


def test_recall_associated(core: MemoryCore) -> None:
    t1 = core.remember_experience(content={"a": 1}, tags={"linked"})
    t2 = core.remember_experience(content={"b": 2}, tags={"linked"})
    core.associate(t1.id, t2.id, RelationType.RELATED_TO)
    results = core.recall_associated(t1.id, depth=1)
    ids = [r.memory.id for r in results]
    assert t2.id in ids


def test_recall_timeline(core: MemoryCore) -> None:
    core.remember_experience(content={"seq": 1})
    core.remember_experience(content={"seq": 2})
    results = core.recall_timeline(limit=5)
    assert len(results) == 2



# Consolidation & Forgetting


def test_consolidate_runs(core: MemoryCore) -> None:
    core.remember_experience(content={"e": 1}, salience=SalienceLevel.HIGH)
    report = core.consolidate()
    assert report.consolidated_count >= 0  # may be 0 if not eligible yet


def test_sleep_consolidation(core: MemoryCore) -> None:
    core.remember_experience(content={"e": 1})
    report = core.sleep_consolidation(depth=2.0)
    assert report.consolidated_count >= 0


def test_reinforce(core: MemoryCore) -> None:
    trace = core.remember_experience(content={"event": "reward"})
    before = trace.strength
    ok = core.reinforce(trace.id, 0.5)
    assert ok is True
    assert trace.strength >= before


def test_pain_encode(core: MemoryCore) -> None:
    trace = core.remember_experience(content={"event": "pain"})
    ok = core.pain_encode(trace.id, 0.9)
    assert ok is True
    assert trace.salience == SalienceLevel.HIGH


def test_apply_forgetting(core: MemoryCore) -> None:
    core.remember_experience(content={"fading": True})
    report = core.apply_forgetting(elapsed_days=1.0)
    assert report.decayed_count >= 0



# Health & Diagnostics


def test_health_snapshot(core: MemoryCore) -> None:
    core.remember_experience(content={"x": 1})
    report = core.health_snapshot()
    assert report.total_memories == 1
    assert report.active_memories == 1


def test_diagnostics_structure(core: MemoryCore) -> None:
    diag = core.diagnostics()
    assert "statistics" in diag
    assert "consolidation" in diag
    assert "forgetting" in diag
    assert "working_memory" in diag
    assert "associations" in diag
    assert "lifecycle_state" in diag


def test_relationship_map(core: MemoryCore) -> None:
    t1 = core.remember_experience(content={"a": 1})
    t2 = core.remember_experience(content={"b": 2})
    core.associate(t1.id, t2.id, RelationType.CAUSES)
    rmap = core.relationship_map(t1.id)
    assert rmap["root"] == t1.id
    assert rmap["edge_count"] >= 1



# Event system


class EventCapture:
    def __init__(self) -> None:
        self.events: list[MemoryEvent] = []

    def on_memory_event(self, event: MemoryEvent) -> None:
        self.events.append(event)


def test_subscriber_receives_store_event() -> None:
    c = MemoryCore()
    c.initialize()
    capture = EventCapture()
    c.subscribe(capture)
    c.remember_experience(content={"x": 1})
    types = [e.event_type for e in capture.events]
    assert MemoryEventType.MEMORY_STORED in types


def test_unsubscribe(core: MemoryCore) -> None:
    capture = EventCapture()
    core.subscribe(capture)
    core.unsubscribe(capture)
    core.remember_experience(content={"y": 1})
    assert capture.events == []
