from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from memory.working.working_memory import WorkingMemory


@pytest.fixture
def wm() -> WorkingMemory:
    return WorkingMemory(capacity=4)


def test_push_and_get(wm: WorkingMemory) -> None:
    slot = wm.push(content={"thought": "analyse input"}, label="current_task")
    result = wm.get(slot.id)
    assert result is not None
    assert result.content["thought"] == "analyse input"


def test_find_by_label(wm: WorkingMemory) -> None:
    wm.push(content={"x": 1}, label="alpha")
    wm.push(content={"x": 2}, label="beta")
    found = wm.find_by_label("alpha")
    assert found is not None
    assert found.content["x"] == 1


def test_expired_slot_not_returned(wm: WorkingMemory) -> None:
    slot = wm.push(content={"stale": True}, ttl_seconds=1)
    slot.expires_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=1)
    assert wm.get(slot.id) is None


def test_get_all_active_excludes_expired(wm: WorkingMemory) -> None:
    wm.push(content={"active": True}, ttl_seconds=300)
    stale = wm.push(content={"stale": True}, ttl_seconds=1)
    stale.expires_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=1)
    active = wm.get_all_active()
    assert len(active) == 1
    assert active[0].content["active"] is True


def test_capacity_evicts_lowest_priority(wm: WorkingMemory) -> None:
    wm.push(content={"p": 1}, priority=1.0)
    wm.push(content={"p": 2}, priority=2.0)
    wm.push(content={"p": 3}, priority=3.0)
    wm.push(content={"p": 4}, priority=4.0)
    # fifth push should evict priority=1.0
    wm.push(content={"p": 5}, priority=5.0)
    active = wm.get_all_active()
    assert len(active) == 4
    priorities = [s.content["p"] for s in active]
    assert 1 not in priorities


def test_remove(wm: WorkingMemory) -> None:
    slot = wm.push(content={"tmp": True})
    assert wm.remove(slot.id) is True
    assert wm.get(slot.id) is None


def test_clear(wm: WorkingMemory) -> None:
    wm.push(content={"a": 1})
    wm.push(content={"b": 2})
    removed = wm.clear()
    assert removed == 2
    assert wm.get_all_active() == []


def test_usage_fraction(wm: WorkingMemory) -> None:
    assert wm.usage == 0.0
    wm.push(content={"a": 1})
    wm.push(content={"b": 2})
    assert abs(wm.usage - 0.5) < 1e-9


def test_is_full(wm: WorkingMemory) -> None:
    for i in range(4):
        wm.push(content={"i": i})
    assert wm.is_full is True


def test_update_priority(wm: WorkingMemory) -> None:
    slot = wm.push(content={"x": 1}, priority=1.0)
    assert wm.update_priority(slot.id, 9.0) is True
    updated = wm.get(slot.id)
    assert updated is not None
    assert updated.priority == 9.0


def test_source_memory_id_stored(wm: WorkingMemory) -> None:
    slot = wm.push(content={"recall": "some facts"}, source_memory_id="mem-123")
    result = wm.get(slot.id)
    assert result is not None
    assert result.source_memory_id == "mem-123"
