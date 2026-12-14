from __future__ import annotations

import pytest

from memory.engines.association_engine import AssociationEngine
from memory.core.models import EpisodicTrace, RelationType


def make_trace(tags: set[str], source: str = "") -> EpisodicTrace:
    t = EpisodicTrace(content={}, tags=tags, source=source)
    return t


@pytest.fixture
def engine() -> AssociationEngine:
    return AssociationEngine()


def test_associate_creates_association(engine: AssociationEngine) -> None:
    assoc = engine.associate("a", "b", RelationType.CAUSES)
    assert assoc.source_id == "a"
    assert assoc.target_id == "b"
    assert assoc.relation == RelationType.CAUSES
    assert engine.association_count() == 1


def test_duplicate_association_reinforces(engine: AssociationEngine) -> None:
    a1 = engine.associate("a", "b", RelationType.RELATED_TO, strength=0.5)
    a2 = engine.associate("a", "b", RelationType.RELATED_TO, strength=0.5)
    assert a1.id == a2.id
    assert a1.reinforcement_count == 1
    assert engine.association_count() == 1


def test_different_relations_are_separate(engine: AssociationEngine) -> None:
    engine.associate("a", "b", RelationType.CAUSES)
    engine.associate("a", "b", RelationType.SUPPORTS)
    assert engine.association_count() == 2


def test_get_associations_returns_both_directions(engine: AssociationEngine) -> None:
    engine.associate("a", "b", RelationType.RELATED_TO)
    engine.associate("c", "a", RelationType.RELATED_TO)
    assocs = engine.get_associations("a")
    neighbor_ids = {a.source_id for a in assocs} | {a.target_id for a in assocs}
    assert "b" in neighbor_ids
    assert "c" in neighbor_ids


def test_get_outgoing_filters_by_relation(engine: AssociationEngine) -> None:
    engine.associate("x", "y", RelationType.CAUSES)
    engine.associate("x", "z", RelationType.SUPPORTS)
    causes = engine.get_outgoing("x", RelationType.CAUSES)
    assert len(causes) == 1
    assert causes[0].target_id == "y"


def test_traverse_bfs(engine: AssociationEngine) -> None:
    engine.associate("root", "a", RelationType.RELATED_TO, strength=0.8)
    engine.associate("a", "b", RelationType.RELATED_TO, strength=0.8)
    engine.associate("b", "c", RelationType.RELATED_TO, strength=0.8)
    reached = engine.traverse("root", depth=2, min_strength=0.5)
    assert "a" in reached
    assert "b" in reached
    assert "c" not in reached  # depth=2 stops at b


def test_traverse_respects_min_strength(engine: AssociationEngine) -> None:
    engine.associate("root", "near", RelationType.RELATED_TO, strength=0.8)
    engine.associate("root", "weak", RelationType.RELATED_TO, strength=0.1)
    reached = engine.traverse("root", depth=1, min_strength=0.5)
    assert "near" in reached
    assert "weak" not in reached


def test_find_similar_by_tag_overlap(engine: AssociationEngine) -> None:
    source = make_trace(tags={"python", "code", "testing"})
    candidate_a = make_trace(tags={"python", "code"})
    candidate_b = make_trace(tags={"java", "enterprise"})
    all_memories = [source, candidate_a, candidate_b]
    similar = engine.find_similar(source, all_memories, limit=5)
    assert candidate_a.id in similar
    assert candidate_b.id not in similar


def test_remove_memory_cleans_up(engine: AssociationEngine) -> None:
    engine.associate("a", "b", RelationType.RELATED_TO)
    engine.associate("b", "c", RelationType.RELATED_TO)
    removed = engine.remove_memory("b")
    assert removed == 2
    assert engine.association_count() == 0


def test_decay_weak_associations(engine: AssociationEngine) -> None:
    a = engine.associate("a", "b", RelationType.RELATED_TO, strength=0.8)
    a.strength = 0.02  # below threshold
    removed = engine.decay_weak_associations(threshold=0.05)
    assert removed == 1
    assert engine.association_count() == 0


def test_density(engine: AssociationEngine) -> None:
    assert engine.density(0) == 0.0
    assert engine.density(1) == 0.0
    engine.associate("a", "b", RelationType.RELATED_TO)
    d = engine.density(2)
    assert d > 0.0
    assert d <= 1.0
