"""Tests for durable SessionManager persistence across restarts."""
from __future__ import annotations

from pathlib import Path

from runtime.models.chat import ChatMessage
from runtime.session.manager import SessionManager


def test_session_manager_persists_and_restores_across_restart(tmp_path: Path):
    store = tmp_path / "sessions.json"
    mgr1 = SessionManager(store_path=store)
    s1 = mgr1.create(client_meta={"transport": "ws", "remote": "127.0.0.1"})
    mgr1.append_message(s1.id, ChatMessage.user_message(s1.id, "Hello SAM"))
    mgr1.append_message(s1.id, ChatMessage.assistant_message(s1.id, "Hello!"))
    # Incomplete placeholder must not be persisted as complete history
    mgr1.append_message(s1.id, ChatMessage.assistant_placeholder(s1.id))
    mgr1.save()

    mgr2 = SessionManager(store_path=store)
    restored = mgr2.get(s1.id)
    assert restored is not None
    assert restored.connected is False
    assert [m.content for m in restored.conversation.messages] == ["Hello SAM", "Hello!"]

    reconnected = mgr2.mark_reconnected(s1.id)
    assert reconnected is not None
    assert reconnected.connected is True
