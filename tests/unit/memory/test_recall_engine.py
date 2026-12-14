from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from memory.engines.association_engine import AssociationEngine
from memory.engines.recall_engine import RecallEngine
from memory.core.models import (
    EpisodicTrace,
    MemoryStatus,
    RecallQuery,
    RelationType,
)


@pytest.fixture
def engine() -> RecallEngine:
    return RecallEngine(AssociationEngine())


def make_trace(
    tags: set[str] | None = None,
    content: dict | None = None,
    strength: float = 1.0,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> EpisodicTrace:
    t = EpisodicTrace(
        content=content or {},
        tags=tags or set(),
    )
    t.strength = strength
    t.status = status
    return t


def test_recall_by_tag_match(engine: RecallEngine) -> None:
    t1 = make_trace(tags={"python", "testing"})
    t2 = make_trace(tags={"java", "enterprise"})
    query = RecallQuery(tags={"python"})
    results = engine.recall(query, [t1, t2])
    ids = [r.memory.id for r in results]
    assert t1.id in ids
    assert t2.id not in ids


def test_recall_by_content_keyword(engine: RecallEngine) -> None:
    t1 = make_trace(content={"text": "deploy the production service"})
    t2 = make_trace(content={"text": "write unit tests"})
    query = RecallQuery(query_text="production service")
    results = engine.recall(query, [t1, t2])
    assert results[0].memory.id == t1.id


def test_recall_excludes_decayed(engine: RecallEngine) -> None:
    alive = make_trace(tags={"alive"})
    dead = make_trace(tags={"alive"}, status=MemoryStatus.DECAYED)
    query = RecallQuery(tags={"alive"})
    results = engine.recall(query, [alive, dead])
    ids = [r.memory.id for r in results]
    assert alive.id in ids
    assert dead.id not in ids


def test_recall_excludes_archived_by_default(engine: RecallEngine) -> None:
    active = make_trace(tags={"x"})
    archived = make_trace(tags={"x"}, status=MemoryStatus.ARCHIVED)
    query = RecallQuery(tags={"x"}, include_archived=False)
    results = engine.recall(query, [active, archived])
    ids = [r.memory.id for r in results]
    assert active.id in ids
    assert archived.id not in ids


def test_recall_includes_archived_when_requested(engine: RecallEngine) -> None:
    archived = make_trace(tags={"x"}, status=MemoryStatus.ARCHIVED, strength=0.5)
    query = RecallQuery(tags={"x"}, include_archived=True)
    results = engine.recall(query, [archived])
    assert len(results) == 1


def test_recall_respects_min_strength(engine: RecallEngine) -> None:
    strong = make_trace(tags={"y"}, strength=0.9)
    weak = make_trace(tags={"y"}, strength=0.05)
    query = RecallQuery(tags={"y"}, min_strength=0.2)
    results = engine.recall(query, [strong, weak])
    ids = [r.memory.id for r in results]
    assert strong.id in ids
    assert weak.id not in ids


def test_recall_respects_max_results(engine: RecallEngine) -> None:
    traces = [make_trace(tags={"z"}) for _ in range(10)]
    query = RecallQuery(tags={"z"}, max_results=3)
    results = engine.recall(query, traces)
    assert len(results) <= 3


def test_recall_results_sorted_by_score(engine: RecallEngine) -> None:
    t1 = make_trace(tags={"alpha", "beta"}, content={"text": "alpha beta gamma"})
    t2 = make_trace(tags={"alpha"})
    query = RecallQuery(tags={"alpha", "beta"}, query_text="alpha beta")
    results = engine.recall(query, [t1, t2])
    assert results[0].memory.id == t1.id


def test_recall_by_id(engine: RecallEngine) -> None:
    t = make_trace(tags={"id_test"})
    found = engine.recall_by_id(t.id, [t])
    assert found is not None
    assert found.id == t.id


def test_recall_by_id_missing_returns_none(engine: RecallEngine) -> None:
    assert engine.recall_by_id("ghost", []) is None


def test_recall_timeline_ordering(engine: RecallEngine) -> None:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    old = make_trace()
    old.created_at = now - timedelta(days=10)
    recent = make_trace()
    recent.created_at = now
    results = engine.recall_timeline([old, recent], limit=10)
    assert results[0].memory.id == recent.id


def test_recall_timeline_time_filter(engine: RecallEngine) -> None:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    in_range = make_trace()
    in_range.created_at = now - timedelta(hours=1)
    out_of_range = make_trace()
    out_of_range.created_at = now - timedelta(days=30)
    results = engine.recall_timeline(
        [in_range, out_of_range],
        start=now - timedelta(days=1),
        end=now,
    )
    ids = [r.memory.id for r in results]
    assert in_range.id in ids
    assert out_of_range.id not in ids


def test_recall_associated(engine: RecallEngine) -> None:
    assoc_engine = engine._associations
    t1 = make_trace(tags={"root"})
    t2 = make_trace(tags={"neighbor"})
    assoc_engine.associate(t1.id, t2.id, RelationType.RELATED_TO, strength=0.8)
    results = engine.recall_associated(t1.id, [t1, t2], depth=1)
    ids = [r.memory.id for r in results]
    assert t2.id in ids


def test_recall_touches_returned_memories(engine: RecallEngine) -> None:
    t = make_trace(tags={"touch_test"})
    assert t.access_count == 0
    engine.recall(RecallQuery(tags={"touch_test"}), [t])
    assert t.access_count == 1


def test_success_rate_tracks_empty_results(engine: RecallEngine) -> None:
    for _ in range(5):
        engine.recall(RecallQuery(tags={"no_match"}), [])
    rate = engine.recent_success_rate()
    assert rate == 0.0
