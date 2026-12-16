from __future__ import annotations

try:
    import pytest
except ImportError:
    import os as _os, sys as _sys
    _here = _os.path.abspath(_os.path.dirname(__file__))
    _root = _here
    while _root != _os.path.dirname(_root):
        if _os.path.exists(_os.path.join(_root, "_pytest_compat.py")):
            break
        _root = _os.path.dirname(_root)
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from _pytest_compat import pytest_stub as pytest  # type: ignore[assignment]
from idle_cycle.consolidation import ConsolidationScheduler
from idle_cycle.exceptions import ConsolidationError
from idle_cycle.models import ConsolidationItem, ConsolidationSource

import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).parent))  # --import-mode=importlib doesn't add this dir to sys.path automatically
from conftest import FakeBrain, FakeReward


def make_item(priority=0.5):
    return ConsolidationItem(
        source=ConsolidationSource.BRAIN_RECENT_EXPERIENCE, reference="ref", priority=priority
    )


def test_queue_and_build_session_orders_by_priority():
    scheduler = ConsolidationScheduler()
    scheduler.queue_item(make_item(priority=0.2))
    scheduler.queue_item(make_item(priority=0.9))
    scheduler.queue_item(make_item(priority=0.5))

    session = scheduler.build_session()
    priorities = [item.priority for item in session.items]
    assert priorities == sorted(priorities, reverse=True)
    assert scheduler.pending_count == 0


def test_build_session_respects_max_items():
    scheduler = ConsolidationScheduler()
    for _ in range(5):
        scheduler.queue_item(make_item())
    session = scheduler.build_session(max_items=2)
    assert len(session.items) == 2
    assert scheduler.pending_count == 3


def test_begin_without_session_raises():
    scheduler = ConsolidationScheduler(brain_port=FakeBrain())
    with pytest.raises(ConsolidationError):
        scheduler.begin()


def test_begin_without_brain_port_raises():
    scheduler = ConsolidationScheduler()
    scheduler.queue_item(make_item())
    scheduler.build_session()
    with pytest.raises(ConsolidationError):
        scheduler.begin()


def test_full_consolidation_cycle_completes():
    brain = FakeBrain()
    scheduler = ConsolidationScheduler(brain_port=brain)
    scheduler.queue_item(make_item())
    scheduler.queue_item(make_item())
    session = scheduler.build_session()

    scheduler.begin()
    ratio = scheduler.poll_progress()
    assert ratio == 1.0
    assert session.is_complete

    closed = scheduler.close_session()
    assert closed is session
    assert scheduler.active_session is None
    assert scheduler.history == (session,)


def test_queue_pending_reward_history_pulls_from_port():
    reward = FakeReward(refs=["r1", "r2"])
    scheduler = ConsolidationScheduler(reward_port=reward)
    scheduler.queue_pending_reward_history()
    assert scheduler.pending_count == 2


def test_queue_pending_reward_history_noop_without_port():
    scheduler = ConsolidationScheduler()
    scheduler.queue_pending_reward_history()
    assert scheduler.pending_count == 0
