from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from memory.episodic.episodic_memory import EpisodicMemory
from memory.core.models import SalienceLevel


@pytest.fixture
def store() -> EpisodicMemory:
    return EpisodicMemory()


def test_record_and_retrieve(store: EpisodicMemory) -> None:
    trace = store.record_experience(
        content={"text": "Spoke with Alice about the project"},
        participants=["alice"],
        outcome="agreed on deadline",
    )
    retrieved = store.retrieve(trace.id)
    assert retrieved is not None
    assert retrieved.id == trace.id
    assert retrieved.access_count == 1


def test_touch_increments_access_count(store: EpisodicMemory) -> None:
    trace = store.record_experience(content={"event": "boot"})
    store.retrieve(trace.id)
    store.retrieve(trace.id)
    assert store.retrieve(trace.id).access_count == 3  # type: ignore[union-attr]


def test_retrieve_missing_returns_none(store: EpisodicMemory) -> None:
    assert store.retrieve("nonexistent-id") is None


def test_delete(store: EpisodicMemory) -> None:
    trace = store.record_experience(content={"x": 1})
    assert store.delete(trace.id) is True
    assert store.retrieve(trace.id) is None
    assert store.count() == 0


def test_query_by_participant(store: EpisodicMemory) -> None:
    store.record_experience(content={"a": 1}, participants=["alice", "bob"])
    store.record_experience(content={"b": 2}, participants=["charlie"])
    results = store.query_by_participant("alice")
    assert len(results) == 1
    assert "alice" in results[0].participants


def test_query_by_time_range(store: EpisodicMemory) -> None:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    t1 = store.record_experience(content={"seq": 1})
    t1.episode_start = now - timedelta(hours=2)
    t2 = store.record_experience(content={"seq": 2})
    t2.episode_start = now

    results = store.query_by_time_range(now - timedelta(hours=1), now + timedelta(minutes=1))
    ids = [r.id for r in results]
    assert t2.id in ids
    assert t1.id not in ids


def test_query_by_outcome_keyword(store: EpisodicMemory) -> None:
    store.record_experience(content={}, outcome="task completed successfully")
    store.record_experience(content={}, outcome="task failed")
    results = store.query_by_outcome_keyword("completed")
    assert len(results) == 1
    assert "completed" in results[0].outcome


def test_close_episode(store: EpisodicMemory) -> None:
    trace = store.record_experience(content={"event": "start"})
    assert trace.episode_end is None
    ok = store.close_episode(trace.id, outcome="done")
    assert ok is True
    assert trace.episode_end is not None
    assert trace.outcome == "done"


def test_most_recent(store: EpisodicMemory) -> None:
    for i in range(5):
        store.record_experience(content={"i": i})
    recent = store.most_recent(3)
    assert len(recent) == 3


def test_pain_and_reward_signals_stored(store: EpisodicMemory) -> None:
    trace = store.record_experience(
        content={"event": "error"},
        pain_signal=0.8,
        reward_signal=0.0,
    )
    assert trace.pain_signal == 0.8
    assert trace.reward_signal == 0.0


def test_salience_effective_with_pain(store: EpisodicMemory) -> None:
    trace = store.record_experience(
        content={"x": 1},
        salience=SalienceLevel.NORMAL,
        pain_signal=0.9,
    )
    assert trace.effective_salience() > float(SalienceLevel.NORMAL.value) / 4.0
