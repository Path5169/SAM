from __future__ import annotations

import pytest

from memory.procedural.procedural_memory import ProceduralMemory


STEPS = [
    {"action": "open_file", "args": {"path": "$path"}},
    {"action": "read_lines", "args": {}},
    {"action": "close_file", "args": {}},
]


@pytest.fixture
def store() -> ProceduralMemory:
    return ProceduralMemory()


def test_learn_skill_and_retrieve_by_name(store: ProceduralMemory) -> None:
    trace = store.learn_skill(skill_name="read_file", steps=STEPS, domain="filesystem")
    result = store.retrieve_by_skill("read_file")
    assert result is not None
    assert result.id == trace.id
    assert len(result.steps) == 3


def test_skill_lookup_case_insensitive(store: ProceduralMemory) -> None:
    store.learn_skill("ParseJSON", steps=[{"action": "parse"}])
    assert store.retrieve_by_skill("parsejson") is not None
    assert store.retrieve_by_skill("PARSEJSON") is not None


def test_retrieve_missing_skill_returns_none(store: ProceduralMemory) -> None:
    assert store.retrieve_by_skill("nonexistent") is None


def test_record_execution_success_updates_rate(store: ProceduralMemory) -> None:
    store.learn_skill("deploy", steps=[])
    store.record_execution("deploy", success=True)
    trace = store.retrieve_by_skill("deploy")
    assert trace is not None
    assert trace.execution_count == 1
    assert trace.success_rate > 0.9


def test_record_execution_failure_lowers_rate(store: ProceduralMemory) -> None:
    store.learn_skill("risky_op", steps=[])
    for _ in range(10):
        store.record_execution("risky_op", success=False)
    trace = store.retrieve_by_skill("risky_op")
    assert trace is not None
    assert trace.success_rate < 0.5


def test_record_execution_missing_skill_returns_false(store: ProceduralMemory) -> None:
    assert store.record_execution("ghost", success=True) is False


def test_query_by_domain(store: ProceduralMemory) -> None:
    store.learn_skill("write_file", steps=[], domain="filesystem")
    store.learn_skill("read_file", steps=[], domain="filesystem")
    store.learn_skill("http_get", steps=[], domain="network")
    results = store.query_by_domain("filesystem")
    assert len(results) == 2


def test_query_by_tag(store: ProceduralMemory) -> None:
    store.learn_skill("compress", steps=[], tags={"file", "compression"})
    store.learn_skill("encrypt", steps=[], tags={"file", "security"})
    store.learn_skill("ping", steps=[], tags={"network"})
    file_skills = store.query_by_tag("file")
    assert len(file_skills) == 2


def test_known_skills(store: ProceduralMemory) -> None:
    store.learn_skill("skill_a", steps=[])
    store.learn_skill("skill_b", steps=[])
    skills = store.known_skills()
    assert "skill_a" in skills
    assert "skill_b" in skills


def test_skills_by_success_rate(store: ProceduralMemory) -> None:
    store.learn_skill("good", steps=[])
    store.learn_skill("bad", steps=[])
    for _ in range(5):
        store.record_execution("bad", success=False)
    ranked = store.skills_by_success_rate()
    assert ranked[0].skill_name == "good"


def test_delete_removes_from_indexes(store: ProceduralMemory) -> None:
    trace = store.learn_skill("temp_skill", steps=[], domain="test")
    store.delete(trace.id)
    assert store.retrieve_by_skill("temp_skill") is None
    assert store.query_by_domain("test") == []


def test_count(store: ProceduralMemory) -> None:
    assert store.count() == 0
    store.learn_skill("s1", steps=[])
    store.learn_skill("s2", steps=[])
    assert store.count() == 2
