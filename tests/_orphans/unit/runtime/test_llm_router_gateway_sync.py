"""Regression tests for LLMRouter <-> UnifiedModelGateway synchronization and /consolidate."""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from brain.llm_bridge import LLMRouter
from intelligence.gateway.model_gateway import UnifiedModelGateway


def test_llm_router_syncs_with_unified_gateway():
    gw = UnifiedModelGateway(default_model="qwen2.5:7b")
    router = LLMRouter("ollama", model="qwen2.5:7b")
    router.attach_unified_gateway(gw)

    assert router.current_backend == "unified_model_gateway"
    assert router.describe()["model"] == "qwen2.5:7b"

    router.set_active("ollama", model="qwen2.5:3b-instruct")
    assert gw._default_model == "qwen2.5:3b-instruct"
    assert router.describe()["model"] == "qwen2.5:3b-instruct"
    assert router.current_backend == "unified_model_gateway"

    router.set_coding_model("deepseek-coder-v2:latest")
    assert gw.coding_model == "deepseek-coder-v2:latest"
    assert router.coding_model == "deepseek-coder-v2:latest"


@pytest.mark.asyncio
async def test_chat_runtime_consolidate_command():
    from runtime.chat.runtime import ChatRuntime
    from runtime.events.router import EventRouter
    from runtime.session.manager import SessionManager

    sessions = SessionManager()
    session = sessions.create()
    router = EventRouter()
    chat = ChatRuntime(MagicMock(), sessions, router)

    mock_mgr = MagicMock()
    mock_mgr.consolidate.return_value = {"decayed_nodes": 3, "pruned_edges": 1}
    chat.memory_manager = mock_mgr

    out = await chat.handle_text(session.id, "/consolidate")
    mock_mgr.consolidate.assert_called_once()
    assert "decayed_nodes=3" in out.text
    assert "pruned_edges=1" in out.text
