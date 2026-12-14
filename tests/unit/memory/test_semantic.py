from __future__ import annotations

import pytest

from memory.semantic.semantic_memory import SemanticMemory


@pytest.fixture
def store() -> SemanticMemory:
    return SemanticMemory()


def test_learn_and_retrieve_by_concept(store: SemanticMemory) -> None:
    trace = store.learn(concept="photosynthesis", definition="Plants convert light to energy")
    result = store.retrieve_by_concept("photosynthesis")
    assert result is not None
    assert result.id == trace.id


def test_concept_lookup_is_case_insensitive(store: SemanticMemory) -> None:
    store.learn(concept="Gravity")
    assert store.retrieve_by_concept("gravity") is not None
    assert store.retrieve_by_concept("GRAVITY") is not None


def test_retrieve_missing_concept_returns_none(store: SemanticMemory) -> None:
    assert store.retrieve_by_concept("dark_matter") is None


def test_query_by_category(store: SemanticMemory) -> None:
    store.learn(concept="mitosis", category="biology")
    store.learn(concept="meiosis", category="biology")
    store.learn(concept="calculus", category="mathematics")
    results = store.query_by_category("biology")
    assert len(results) == 2


def test_query_by_tag(store: SemanticMemory) -> None:
    store.learn(concept="neuron", tags={"neuroscience", "biology"})
    store.learn(concept="synapse", tags={"neuroscience", "biology"})
    store.learn(concept="integer", tags={"mathematics"})
    results = store.query_by_tag("neuroscience")
    assert len(results) == 2


def test_relate_concepts(store: SemanticMemory) -> None:
    store.learn(concept="neuron")
    store.learn(concept="synapse")
    ok = store.relate_concepts("neuron", "synapse", "connects_to")
    assert ok is True
    related = store.get_related_concepts("neuron", relation="connects_to")
    assert len(related) == 1
    assert related[0].concept == "synapse"


def test_relate_concepts_missing_source_returns_false(store: SemanticMemory) -> None:
    store.learn(concept="synapse")
    assert store.relate_concepts("missing", "synapse", "part_of") is False


def test_evolve_confidence(store: SemanticMemory) -> None:
    store.learn(concept="hypothesis", confidence=0.5)
    store.evolve_confidence("hypothesis", 0.3)
    trace = store.retrieve_by_concept("hypothesis")
    assert trace is not None
    assert abs(trace.confidence - 0.8) < 1e-9


def test_confidence_clamped_to_one(store: SemanticMemory) -> None:
    store.learn(concept="fact", confidence=0.9)
    store.evolve_confidence("fact", 0.5)
    trace = store.retrieve_by_concept("fact")
    assert trace is not None
    assert trace.confidence == 1.0


def test_confidence_clamped_to_zero(store: SemanticMemory) -> None:
    store.learn(concept="rumour", confidence=0.1)
    store.evolve_confidence("rumour", -0.5)
    trace = store.retrieve_by_concept("rumour")
    assert trace is not None
    assert trace.confidence == 0.0


def test_delete_removes_from_indexes(store: SemanticMemory) -> None:
    trace = store.learn(concept="quark", category="physics", tags={"physics"})
    store.delete(trace.id)
    assert store.retrieve_by_concept("quark") is None
    assert store.query_by_category("physics") == []


def test_update_reindexes(store: SemanticMemory) -> None:
    trace = store.learn(concept="atom", category="physics")
    trace.category = "chemistry"
    store.update(trace)
    assert store.query_by_category("chemistry") != []
    assert store.query_by_category("physics") == []


def test_known_concepts(store: SemanticMemory) -> None:
    store.learn(concept="alpha")
    store.learn(concept="beta")
    concepts = store.known_concepts()
    assert "alpha" in concepts
    assert "beta" in concepts


def test_count(store: SemanticMemory) -> None:
    assert store.count() == 0
    store.learn(concept="one")
    store.learn(concept="two")
    assert store.count() == 2
