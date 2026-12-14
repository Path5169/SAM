from __future__ import annotations

"""
End-to-end scenario tests.

Each test exercises a complete memory lifecycle flow as described in the
design specification, verifying that all subsystems cooperate correctly.
"""

import pytest

from memory.core.memory_core import MemoryCore
from memory.core.models import (
    MemoryStatus,
    MemoryType,
    RecallQuery,
    RelationType,
    SalienceLevel,
)


@pytest.fixture
def sam() -> MemoryCore:
    core = MemoryCore()
    core.initialize()
    return core



# Scenario 1: Experience Formation
# Event → Episodic Memory → Association Engine → Stored


def test_scenario_experience_formation(sam: MemoryCore) -> None:
    trace = sam.remember_experience(
        content={"event": "user introduced themselves", "user": "Alice"},
        participants=["alice"],
        tags={"introduction", "user", "alice"},
        context={"session": "session-001"},
        source="sensory",
    )
    assert trace.id is not None
    assert trace.memory_type == MemoryType.EPISODIC

    results = sam.recall(RecallQuery(tags={"alice"}))
    assert len(results) > 0
    assert results[0].memory.id == trace.id



# Scenario 2: Knowledge Learning
# Information → Semantic Memory → Knowledge Graph → Stored


def test_scenario_knowledge_learning(sam: MemoryCore) -> None:
    sam.learn("Python", definition="A high-level programming language", category="programming")
    sam.learn("pytest", definition="A testing framework for Python", category="programming")
    sam.relate_concepts("pytest", "Python", "depends_on")

    python_trace = sam.semantic.retrieve_by_concept("Python")
    pytest_trace = sam.semantic.retrieve_by_concept("pytest")
    assert python_trace is not None
    assert pytest_trace is not None

    related = sam.semantic.get_related_concepts("pytest", "depends_on")
    assert any(r.concept == "Python" for r in related)



# Scenario 3: Skill Learning and Execution
# Brain learns skill → Actuation executes → ProceduralMemory updated


def test_scenario_skill_learning_and_execution(sam: MemoryCore) -> None:
    sam.learn_skill(
        skill_name="send_email",
        steps=[
            {"action": "compose", "args": {"to": "$recipient", "subject": "$subject"}},
            {"action": "authenticate", "args": {"service": "smtp"}},
            {"action": "send", "args": {}},
        ],
        preconditions={"network": "available"},
        postconditions={"email_sent": True},
        domain="communication",
    )

    trace = sam.procedural.retrieve_by_skill("send_email")
    assert trace is not None
    assert len(trace.steps) == 3

    sam.record_skill_execution("send_email", success=True)
    sam.record_skill_execution("send_email", success=True)
    sam.record_skill_execution("send_email", success=False)

    updated = sam.procedural.retrieve_by_skill("send_email")
    assert updated is not None
    assert updated.execution_count == 3
    assert 0.5 < updated.success_rate < 1.0



# Scenario 4: Memory Recall by Brain
# Brain Query → Recall Engine → Relevant Memories → Returned


def test_scenario_brain_recall(sam: MemoryCore) -> None:
    sam.remember_experience(
        content={"task": "deployed service to staging"},
        tags={"deployment", "staging", "devops"},
        outcome="success",
    )
    sam.remember_experience(
        content={"task": "deployed service to production"},
        tags={"deployment", "production", "devops"},
        outcome="success",
    )
    sam.remember_experience(
        content={"task": "wrote documentation"},
        tags={"docs", "writing"},
        outcome="completed",
    )

    results = sam.recall(RecallQuery(
        query_text="deploy service",
        tags={"deployment"},
        max_results=5,
        requester="brain",
    ))

    assert len(results) == 2
    for r in results:
        assert "deployment" in r.memory.tags



# Scenario 5: Consolidation During Sleep
# Recent Experiences → Idle Cycle → Consolidation Engine → Long-Term


def test_scenario_sleep_consolidation(sam: MemoryCore) -> None:
    traces = []
    for i in range(5):
        t = sam.remember_experience(
            content={"day_event": f"event_{i}"},
            tags={"daily"},
            salience=SalienceLevel.NORMAL,
        )
        traces.append(t)

    strengths_before = [t.strength for t in traces]

    report = sam.sleep_consolidation(depth=1.5)
    assert report.consolidated_count == 5

    strengths_after = [t.strength for t in traces]
    improvements = sum(1 for b, a in zip(strengths_before, strengths_after) if a >= b)
    assert improvements == 5

    for t in traces:
        assert t.status == MemoryStatus.CONSOLIDATED



# Scenario 6: Pain-Encoded Memory
# Painful event → higher salience → slower forgetting


def test_scenario_pain_encoded_memory_persists(sam: MemoryCore) -> None:
    painful = sam.remember_experience(
        content={"event": "critical system failure"},
        tags={"failure", "critical"},
        pain_signal=0.9,
    )
    normal = sam.remember_experience(
        content={"event": "routine log entry"},
        tags={"routine"},
        pain_signal=0.0,
    )

    sam.apply_forgetting(elapsed_days=30.0)

    assert painful.strength > normal.strength
    assert painful.salience == SalienceLevel.HIGH



# Scenario 7: Reward Reinforcement
# Reward signals → memory strengthened → consolidates faster


def test_scenario_reward_reinforcement(sam: MemoryCore) -> None:
    trace = sam.remember_experience(
        content={"action": "solved difficult problem"},
        tags={"achievement"},
    )
    strength_before = trace.strength

    sam.reinforce(trace.id, reward_signal=0.8)

    assert trace.strength >= strength_before
    assert trace.reward_signal > 0



# Scenario 8: Forgetting Low-Relevance Memories
# Low Relevance → Forgetting Engine → Archive or Removal


def test_scenario_forgetting_low_relevance(sam: MemoryCore) -> None:
    fading = sam.remember_experience(
        content={"event": "unremarkable idle state"},
        tags={"idle"},
        salience=SalienceLevel.LOW,
    )
    important = sam.remember_experience(
        content={"event": "critical configuration loaded"},
        tags={"config", "critical"},
        salience=SalienceLevel.CRITICAL,
    )

    for _ in range(10):
        sam.apply_forgetting(elapsed_days=5.0)

    assert fading.strength < important.strength
    assert important.salience == SalienceLevel.CRITICAL



# Scenario 9: Associative Recall
# Context-based graph traversal from a seed memory


def test_scenario_associative_recall(sam: MemoryCore) -> None:
    project = sam.learn(
        concept="ProjectAlpha",
        definition="A machine learning initiative",
        tags={"project", "ml"},
    )
    conversation = sam.remember_experience(
        content={"discussion": "roadmap for ProjectAlpha"},
        tags={"meeting", "project"},
    )
    outcome = sam.remember_experience(
        content={"result": "approved budget for ProjectAlpha"},
        tags={"budget", "project"},
    )

    sam.associate(project.id, conversation.id, RelationType.RELATED_TO)
    sam.associate(conversation.id, outcome.id, RelationType.CAUSES)

    results = sam.recall_associated(project.id, depth=2)
    ids = [r.memory.id for r in results]

    assert conversation.id in ids
    assert outcome.id in ids



# Scenario 10: Self Model Integration
# Application identity and capability stored and recalled


def test_scenario_self_model_integration(sam: MemoryCore) -> None:
    sam.remember_experience(
        content={"capability_added": "natural_language_processing"},
        source="self_model",
        tags={"self", "capability"},
    )
    sam.remember_experience(
        content={"identity_update": "version 2.0 initialised"},
        source="self_model",
        tags={"self", "version"},
    )

    self_memories = sam.recall(RecallQuery(tags={"self"}, max_results=10))
    assert len(self_memories) == 2
    for r in self_memories:
        assert r.memory.source == "self_model"



# Scenario 11: Working Memory in Reasoning
# Brain loads context into working memory, reasons, then clears


def test_scenario_working_memory_reasoning_cycle(sam: MemoryCore) -> None:
    trace = sam.remember_experience(
        content={"fact": "user prefers concise responses"},
        tags={"preference", "user"},
    )

    slot = sam.push_to_working_memory(
        content=trace.content,
        label="active_preference",
        source_memory_id=trace.id,
        priority=2.0,
        ttl_seconds=600,
    )
    assert slot.source_memory_id == trace.id

    active = sam.get_working_memory()
    assert any(s.label == "active_preference" for s in active)

    sam.clear_working_memory()
    assert sam.get_working_memory() == []



# Scenario 12: Health Monitoring Over Time


def test_scenario_health_monitoring(sam: MemoryCore) -> None:
    for i in range(10):
        sam.remember_experience(content={"seq": i}, tags={f"event_{i}"})

    report = sam.health_snapshot()
    assert report.total_memories == 10
    assert report.active_memories == 10
    assert report.avg_strength > 0

    alerts = sam.health_snapshot()
    assert alerts is not None
