"""tests/unit/hub/test_registry_persistence.py

Verifies hub.registry.SpokeRegistry's optional durable-persistence path
(hub.storage.HubPersistence): spoke info and conversation feeds must
survive a simulated hub restart (a fresh SpokeRegistry + a fresh
HubPersistence pointed at the same SQLite file), and a bare
SpokeRegistry() with no persistence backend must behave exactly as before
(pure in-memory, nothing written to disk).
"""
from __future__ import annotations

import asyncio

import pytest

from hub.models import ConversationTurn, SpokeInfo
from hub.registry import SpokeRegistry
from hub.storage import HubPersistence


def _spoke(spoke_id="dev-1", nickname="Pixel"):
    return SpokeInfo(spoke_id=spoke_id, nickname=nickname, platform="android", sam_version="1.0")


async def _noop_sender(_frame: str) -> None:
    return None


def test_bare_registry_has_no_persistence_and_works_as_before():
    reg = SpokeRegistry()
    reg.register(_spoke(), _noop_sender)
    reg.add_turn(ConversationTurn(spoke_id="dev-1", role="user", content="hi"))
    assert reg.get_spoke("dev-1") is not None
    assert reg.get_feed("dev-1")[0].content == "hi"


def test_spoke_and_feed_survive_a_simulated_restart(tmp_path):
    db_path = tmp_path / "hub_registry.sqlite3"

    # "Session 1": hub is running, a device pairs, talks, and the hub is
    # then killed (no graceful unregister -- that's the crash/restart case
    # this is meant to cover).
    persistence_1 = HubPersistence(db_path)
    reg_1 = SpokeRegistry(persistence=persistence_1)
    reg_1.register(_spoke(nickname="Pixel 8"), _noop_sender)
    reg_1.add_turn(ConversationTurn(spoke_id="dev-1", role="user", content="turn one"))
    reg_1.add_turn(ConversationTurn(spoke_id="dev-1", role="assistant", content="turn two"))
    reg_1.update("dev-1", cpu_pct=42.0)
    persistence_1.close()

    # "Session 2": brand new process, brand new SpokeRegistry, pointed at
    # the same on-disk file -- this is the restart.
    persistence_2 = HubPersistence(db_path)
    reg_2 = SpokeRegistry(persistence=persistence_2)
    reg_2.load_from_persistence()

    info = reg_2.get_spoke("dev-1")
    assert info is not None
    assert info.nickname == "Pixel 8"
    assert info.cpu_pct == 42.0

    feed = reg_2.get_feed("dev-1")
    assert [t.content for t in feed] == ["turn one", "turn two"]


def test_feed_survives_even_after_graceful_unregister(tmp_path):
    """Disconnecting isn't 'forget this device' -- only the live spoke
    entry is removed on unregister; conversation history stays queryable
    for when the same device_id reconnects."""
    db_path = tmp_path / "hub_registry.sqlite3"
    persistence = HubPersistence(db_path)
    reg = SpokeRegistry(persistence=persistence)
    reg.register(_spoke(), _noop_sender)
    reg.add_turn(ConversationTurn(spoke_id="dev-1", role="user", content="hello"))
    reg.unregister("dev-1")

    assert reg.get_spoke("dev-1") is None  # no longer "connected"
    assert [t.content for t in persistence.load_feed("dev-1")] == ["hello"]


def test_turns_are_capped_per_spoke_on_disk(tmp_path):
    persistence = HubPersistence(tmp_path / "hub_registry.sqlite3")
    from hub.storage import MAX_TURNS_PER_SPOKE
    reg = SpokeRegistry(persistence=persistence)
    reg.register(_spoke(), _noop_sender)
    for i in range(MAX_TURNS_PER_SPOKE + 50):
        reg.add_turn(ConversationTurn(spoke_id="dev-1", role="user", content=f"turn {i}"))

    stored = persistence.load_feed("dev-1")
    assert len(stored) == MAX_TURNS_PER_SPOKE
    # oldest were trimmed, most recent kept
    assert stored[-1].content == f"turn {MAX_TURNS_PER_SPOKE + 49}"
