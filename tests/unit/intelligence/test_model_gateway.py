"""Tests for intelligence.gateway.model_gateway.

Tests the unified gateway's core functionality: model selection, resource
budgeting, adapter compatibility, and fallback behavior. Uses mocked
Ollama calls — integration tests against a real Ollama server are separate.
"""
from __future__ import annotations

import asyncio
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

import sys
from pathlib import Path
# Ensure SAM root is importable
sam_root = str(Path(__file__).resolve().parents[3])
if sam_root not in sys.path:
    sys.path.insert(0, sam_root)

from intelligence.gateway.schemas import (
    InferenceRequest,
    InferenceResult,
    InferenceRole,
    InferenceStatus,
    ToolCallResult,
)
from intelligence.gateway.model_gateway import (
    UnifiedModelGateway,
    ModelSlot,
    ResourceBudget,
)


# ---- ResourceBudget tests ----

class TestResourceBudget:
    def test_initial_state(self):
        budget = ResourceBudget(vram_total_mb=6144, read_live=False)
        assert budget.vram_total_mb == 6144
        assert len(budget._resident_models) == 0
    
    def test_mark_loaded_and_unloaded(self):
        budget = ResourceBudget(vram_total_mb=6144, read_live=False)
        budget.mark_loaded("model_a", 4700)
        assert "model_a" in budget._resident_models
        assert budget._resident_models["model_a"] == 4700
        
        budget.mark_unloaded("model_a")
        assert "model_a" not in budget._resident_models
    
    def test_can_load_within_budget(self):
        budget = ResourceBudget(vram_total_mb=6144, read_live=False)
        # With nothing loaded, a 4700MB model should fit
        # (6144 - 500 overhead = 5644 free)
        assert budget.can_load("model_a", 4700)
    
    def test_can_load_already_resident(self):
        budget = ResourceBudget(vram_total_mb=6144, read_live=False)
        budget.mark_loaded("model_a", 4700)
        # Already loaded — always fits
        assert budget.can_load("model_a", 4700)
    
    def test_cannot_load_exceeds_budget(self):
        budget = ResourceBudget(vram_total_mb=6144, read_live=False)
        budget.mark_loaded("model_a", 4700)
        # With model_a loaded, free = 6144 - 4700 - 500 = 944
        assert not budget.can_load("model_b", 2000)
    
    def test_status(self):
        budget = ResourceBudget(vram_total_mb=6144, read_live=False)
        budget.mark_loaded("test", 1000)
        s = budget.status()
        assert s["vram_total_mb"] == 6144
        assert "test" in s["resident_models"]


# ---- ModelSlot tests ----

class TestModelSlot:
    def test_creation(self):
        slot = ModelSlot(
            model_id="ollama:qwen2.5:7b",
            ollama_name="qwen2.5:7b",
            roles=frozenset({InferenceRole.CHAT}),
            estimated_vram_mb=4700,
        )
        assert slot.model_id == "ollama:qwen2.5:7b"
        assert not slot.is_resident
        assert slot.call_count == 0


# ---- Gateway model selection tests ----

class TestModelSelection:
    def _make_gateway(self) -> UnifiedModelGateway:
        gw = UnifiedModelGateway.__new__(UnifiedModelGateway)
        gw._slots = {
            "ollama:qwen2.5:7b": ModelSlot(
                model_id="ollama:qwen2.5:7b",
                ollama_name="qwen2.5:7b",
                roles=frozenset({InferenceRole.CHAT, InferenceRole.TOOL, InferenceRole.PLANNING}),
                estimated_vram_mb=4700,
                priority=10,
            ),
            "ollama:deepseek-coder-v2:latest": ModelSlot(
                model_id="ollama:deepseek-coder-v2:latest",
                ollama_name="deepseek-coder-v2:latest",
                roles=frozenset({InferenceRole.CODING}),
                estimated_vram_mb=8900,
                priority=5,
            ),
            "ollama:qwen2.5:3b-instruct": ModelSlot(
                model_id="ollama:qwen2.5:3b-instruct",
                ollama_name="qwen2.5:3b-instruct",
                roles=frozenset({InferenceRole.CHAT, InferenceRole.PLANNING}),
                estimated_vram_mb=1900,
                priority=1,
            ),
        }
        gw._initialized = True
        return gw
    
    def test_selects_chat_model_for_chat_role(self):
        gw = self._make_gateway()
        req = InferenceRequest(role=InferenceRole.CHAT)
        slot = gw._select_model(req)
        assert slot is not None
        assert slot.ollama_name == "qwen2.5:7b"
    
    def test_selects_coding_model_for_coding_role(self):
        gw = self._make_gateway()
        req = InferenceRequest(role=InferenceRole.CODING)
        slot = gw._select_model(req)
        assert slot is not None
        assert slot.ollama_name == "deepseek-coder-v2:latest"
    
    def test_explicit_model_preference(self):
        gw = self._make_gateway()
        req = InferenceRequest(
            role=InferenceRole.CHAT,
            preferred_model="qwen2.5:3b-instruct",
        )
        slot = gw._select_model(req)
        assert slot is not None
        assert slot.ollama_name == "qwen2.5:3b-instruct"
    
    def test_prefers_resident_model(self):
        gw = self._make_gateway()
        # Mark the smaller model as already loaded
        gw._slots["ollama:qwen2.5:3b-instruct"].is_resident = True
        req = InferenceRequest(role=InferenceRole.CHAT)
        slot = gw._select_model(req)
        # Should prefer the resident model when it matches the role
        # Actually the 7b has higher priority, so it wins unless resident
        # Let's make 3b also high priority to test residency preference
        gw._slots["ollama:qwen2.5:3b-instruct"].priority = 10
        slot = gw._select_model(req)
        assert slot.is_resident  # prefers the already-loaded one
    
    def test_fallback_to_chat_when_role_missing(self):
        gw = self._make_gateway()
        req = InferenceRequest(role=InferenceRole.VISION)  # no vision model
        slot = gw._select_model(req)
        # Should fall back to a CHAT-capable model
        assert slot is not None
        assert InferenceRole.CHAT in slot.roles


# ---- Gateway adapter tests ----

class TestAdapters:
    def test_as_chat_caller_signature(self):
        gw = UnifiedModelGateway.__new__(UnifiedModelGateway)
        gw._initialized = True
        gw._slots = {}
        gw._budget = ResourceBudget()
        gw._queue = MagicMock()
        gw._total_requests = 0
        gw._total_errors = 0
        gw._current_resident_model = None
        gw._ollama_host = "http://localhost:11434"
        
        caller = gw.as_chat_caller()
        assert callable(caller)
        # Verify it accepts the LLMCaller signature (system, messages)
        import inspect
        sig = inspect.signature(caller)
        params = list(sig.parameters.keys())
        assert params == ["system", "messages"]
    
    def test_as_tool_caller_signature(self):
        gw = UnifiedModelGateway.__new__(UnifiedModelGateway)
        gw._initialized = True
        gw._slots = {}
        gw._budget = ResourceBudget()
        gw._queue = MagicMock()
        gw._total_requests = 0
        gw._total_errors = 0
        gw._current_resident_model = None
        gw._ollama_host = "http://localhost:11434"
        
        caller = gw.as_tool_caller()
        assert callable(caller)
    
    def test_hot_swap_interface(self):
        gw = UnifiedModelGateway.__new__(UnifiedModelGateway)
        gw._default_model = "qwen2.5:7b"
        gw._coding_model = "deepseek-coder-v2:latest"
        gw._slots = {
            "primary": ModelSlot(
                model_id="primary",
                ollama_name="qwen2.5:7b",
                roles=frozenset({InferenceRole.CHAT}),
                estimated_vram_mb=4700,
                priority=10,
            )
        }
        
        assert gw.current_backend == "ollama"
        assert gw.describe()["model"] == "qwen2.5:7b"
        assert gw.coding_model == "deepseek-coder-v2:latest"


# ---- Schema tests ----

class TestSchemas:
    def test_inference_request_defaults(self):
        req = InferenceRequest()
        assert req.role == InferenceRole.CHAT
        assert req.timeout_seconds == 120.0
        assert not req.json_mode
    
    def test_inference_result_success(self):
        result = InferenceResult(text="Hello", model_id="test")
        assert result.status == InferenceStatus.SUCCESS
        assert result.text == "Hello"
    
    def test_inference_result_with_tool_calls(self):
        result = InferenceResult(
            tool_calls=[
                ToolCallResult(id="tc1", name="hand.read_file", args={"path": "/test"})
            ]
        )
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "hand.read_file"


# ---- Gateway status tests ----

class TestGatewayStatus:
    def test_status_reports_all_models(self):
        gw = UnifiedModelGateway.__new__(UnifiedModelGateway)
        gw._initialized = True
        gw._total_requests = 42
        gw._total_errors = 3
        gw._current_resident_model = "ollama:qwen2.5:7b"
        gw._budget = ResourceBudget()
        gw._slots = {
            "ollama:qwen2.5:7b": ModelSlot(
                model_id="ollama:qwen2.5:7b",
                ollama_name="qwen2.5:7b",
                roles=frozenset({InferenceRole.CHAT}),
                estimated_vram_mb=4700,
                call_count=40,
            ),
        }
        
        status = gw.status()
        assert status["initialized"] is True
        assert status["total_requests"] == 42
        assert "ollama:qwen2.5:7b" in status["models"]
        assert status["models"]["ollama:qwen2.5:7b"]["call_count"] == 40
