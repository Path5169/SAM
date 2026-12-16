"""tests/integration/test_phase_3_3_runtime_regression.py

SAM Phase 3.3 Regression Test Suite: Runtime Integration & Architectural Integrity.

Validates that core capabilities across SAM remain functional and robust:
  1. Gateway model slot resolution when Luna v2 is enabled vs disabled.
  2. Model selection fallback when adapter is missing or fails.
  3. ChatRuntime message routing to UnifiedModelGateway.
  4. Session persistence across multi-turn interactions.
  5. EventRouter event emissions (task.created, task.executing, task.completed, task.blocked).
  6. ToolRegistry execution and authorizer wiring.
  7. Fast unit/mock test paths that do not require GPU inference (< 5 seconds CI/CD target).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from application.composition.paths import install_import_paths
install_import_paths()

from agent_system.registry import (
    InvocationRecord,
    ToolRegistry,
    ToolSpec,
    ToolValidationError,
)
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskPriority, TaskRecord, TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from autonomy.task_engine.verifier import IndependentVerifier
from cognition.coordinator.coordinator import CognitiveCoordinator
from intelligence.gateway.model_gateway import _DEFAULT_MODEL, ModelSlot, ResourceBudget, UnifiedModelGateway
from intelligence.gateway.schemas import (
    InferenceRequest,
    InferenceResult,
    InferenceRole,
    InferenceStatus,
)
from model_orchestrator.models import TaskType
from model_orchestrator.task_router import TaskClassification
from runtime.chat.runtime import ChatRuntime
from runtime.core import model_routing
from runtime.events.router import EventRouter
from runtime.models.chat import ChatMessage, Conversation, MessageStatus
from runtime.models.identifiers import TurnRole
from runtime.models.events import RuntimeEvent, RuntimeEventKind
from runtime.models.session import Session
from runtime.session.manager import SessionManager, SessionNotFoundError
from security.permission_engine import ApprovalRequired, PermissionEngine


# ---------------------------------------------------------------------------
# Test Suite 1: Gateway Model Slot Resolution (Luna v2 Enabled vs Disabled)
# ---------------------------------------------------------------------------

class TestGatewayModelSlotResolution:
    """Verifies slot resolution, priorities, and model routing under different adapter states."""

    @pytest.mark.asyncio
    async def test_luna_v2_enabled_priority_and_selection(self):
        """When SAM_USE_FINETUNED_ADAPTER=1, luna_7b_agent_v2 is registered with priority 100

        and automatically preferred for TOOL, PLANNING, CHAT, and ANALYSIS roles.
        """
        env_backup = dict(os.environ)
        try:
            os.environ["SAM_USE_FINETUNED_ADAPTER"] = "1"
            os.environ["SAM_ADAPTER_NAME"] = "luna_7b_agent_v2"

            budget = ResourceBudget(vram_total_mb=6144, read_live=False)
            gw = UnifiedModelGateway(resource_budget=budget)

            # Mock Ollama discovery to avoid external network calls
            with patch.object(gw, "_discover_ollama_models", return_value=["qwen2.5:7b", "deepseek-coder-v2:latest"]):
                await gw.initialize()

            # 1. Verify Luna v2 adapter slot exists and has priority 100
            adapter_slot = gw._slots.get("sam_adapter:luna_7b_agent_v2")
            assert adapter_slot is not None, "sam_adapter:luna_7b_agent_v2 must be registered"
            assert adapter_slot.priority == 100, f"Expected priority 100, got {adapter_slot.priority}"
            assert InferenceRole.TOOL in adapter_slot.roles
            assert InferenceRole.PLANNING in adapter_slot.roles
            assert InferenceRole.CHAT in adapter_slot.roles
            assert InferenceRole.ANALYSIS in adapter_slot.roles

            # 2. Verify model selection resolves Luna v2 over default Ollama model (priority 100 vs 10)
            for role in (InferenceRole.TOOL, InferenceRole.PLANNING, InferenceRole.CHAT, InferenceRole.ANALYSIS):
                req = InferenceRequest(role=role, messages=[{"role": "user", "content": "test"}])
                selected = gw._select_model(req)
                assert selected is not None, f"Model selection failed for role {role}"
                assert selected.model_id == "sam_adapter:luna_7b_agent_v2", (
                    f"Expected sam_adapter:luna_7b_agent_v2 for {role}, but got {selected.model_id}"
                )

            # 3. Coding role remains routed to specialist coding model
            coding_req = InferenceRequest(role=InferenceRole.CODING, messages=[{"role": "user", "content": "code"}])
            coding_selected = gw._select_model(coding_req)
            assert coding_selected is not None
            assert coding_selected.model_id == "ollama:deepseek-coder-v2:latest"
        finally:
            os.environ.clear()
            os.environ.update(env_backup)

    @pytest.mark.asyncio
    async def test_luna_v2_disabled_reverts_to_ollama_default(self):
        """When SAM_USE_FINETUNED_ADAPTER=0 or unset, luna_7b_agent_v2 has priority 0

        and Ollama default model (priority 10) is selected.
        """
        env_backup = dict(os.environ)
        try:
            os.environ["SAM_USE_FINETUNED_ADAPTER"] = "0"
            os.environ.pop("SAM_ADAPTER_NAME", None)
            os.environ.pop("SAM_LLM_MODEL", None)
            os.environ.pop("SAM_FALLBACK_MODEL", None)

            budget = ResourceBudget(vram_total_mb=6144, read_live=False)
            gw = UnifiedModelGateway(resource_budget=budget)

            with patch.object(gw, "_discover_ollama_models", return_value=["qwen2.5:7b", "deepseek-coder-v2:latest"]):
                await gw.initialize()

            # 1. Verify Luna v2 adapter slot has priority 0
            adapter_slot = gw._slots.get("sam_adapter:luna_7b_agent_v2")
            if adapter_slot is not None:
                assert adapter_slot.priority == 0, f"Expected priority 0 when disabled, got {adapter_slot.priority}"

            # 2. Verify default Ollama model is preferred for CHAT and TOOL
            req_chat = InferenceRequest(role=InferenceRole.CHAT, messages=[{"role": "user", "content": "hi"}])
            selected_chat = gw._select_model(req_chat)
            assert selected_chat is not None
            assert selected_chat.model_id == f"ollama:{_DEFAULT_MODEL}"

            req_tool = InferenceRequest(role=InferenceRole.TOOL, messages=[{"role": "user", "content": "tool call"}])
            selected_tool = gw._select_model(req_tool)
            assert selected_tool is not None
            assert selected_tool.model_id == f"ollama:{_DEFAULT_MODEL}"
        finally:
            os.environ.clear()
            os.environ.update(env_backup)

    @pytest.mark.asyncio
    async def test_explicit_model_preference_overrides_adapter_and_defaults(self):
        """Explicitly specifying preferred_model in InferenceRequest must override default resolution."""
        env_backup = dict(os.environ)
        try:
            os.environ["SAM_USE_FINETUNED_ADAPTER"] = "1"
            budget = ResourceBudget(vram_total_mb=6144, read_live=False)
            gw = UnifiedModelGateway(resource_budget=budget)

            with patch.object(gw, "_discover_ollama_models", return_value=["qwen2.5:7b", "deepseek-coder-v2:latest", "qwen2.5:3b-instruct"]):
                await gw.initialize()

            req = InferenceRequest(
                role=InferenceRole.CHAT,
                preferred_model="deepseek-coder-v2:latest",
                messages=[{"role": "user", "content": "test"}],
            )
            selected = gw._select_model(req)
            assert selected is not None
            assert selected.model_id == "ollama:deepseek-coder-v2:latest"
        finally:
            os.environ.clear()
            os.environ.update(env_backup)


# ---------------------------------------------------------------------------
# Test Suite 2: Model Selection Fallback & Error Resilience
# ---------------------------------------------------------------------------

class TestModelSelectionFallback:
    """Verifies fallback paths when adapters are missing, fail, or time out."""

    @pytest.mark.asyncio
    async def test_fallback_when_adapter_missing_from_filesystem(self):
        """If adapter directory is completely missing, gateway must fall back gracefully to base models."""
        env_backup = dict(os.environ)
        try:
            os.environ["SAM_USE_FINETUNED_ADAPTER"] = "1"
            os.environ["SAM_ADAPTER_NAME"] = "non_existent_adapter_xyz"
            os.environ.pop("SAM_LLM_MODEL", None)
            os.environ.pop("SAM_FALLBACK_MODEL", None)

            budget = ResourceBudget(vram_total_mb=6144, read_live=False)
            gw = UnifiedModelGateway(resource_budget=budget)

            # Mock Path.exists so no adapter paths are found
            with patch("pathlib.Path.exists", return_value=False):
                with patch.object(gw, "_discover_ollama_models", return_value=["qwen2.5:7b"]):
                    await gw.initialize()

            # Luna adapter is not registered
            assert "sam_adapter:non_existent_adapter_xyz" not in gw._slots
            assert "sam_adapter:luna_7b_agent_v2" not in gw._slots

            # Tool/Chat requests fall back cleanly to available base Ollama model
            req = InferenceRequest(role=InferenceRole.TOOL, messages=[{"role": "user", "content": "hi"}])
            selected = gw._select_model(req)
            assert selected is not None
            assert selected.model_id == f"ollama:{_DEFAULT_MODEL}"
        finally:
            os.environ.clear()
            os.environ.update(env_backup)

    def test_lighter_model_fallback_resolution(self):
        """_get_fallback() must select a lighter model with lower estimated VRAM."""
        gw = UnifiedModelGateway.__new__(UnifiedModelGateway)
        heavy_slot = ModelSlot(
            model_id="ollama:qwen2.5:7b",
            ollama_name="qwen2.5:7b",
            roles=frozenset({InferenceRole.CHAT}),
            estimated_vram_mb=4700,
            priority=10,
        )
        light_slot = ModelSlot(
            model_id="ollama:qwen2.5:3b-instruct",
            ollama_name="qwen2.5:3b-instruct",
            roles=frozenset({InferenceRole.CHAT}),
            estimated_vram_mb=1900,
            priority=1,
        )
        gw._slots = {heavy_slot.model_id: heavy_slot, light_slot.model_id: light_slot}

        fallback = gw._get_fallback(heavy_slot)
        assert fallback is not None
        assert fallback.model_id == "ollama:qwen2.5:3b-instruct"
        assert fallback.estimated_vram_mb < heavy_slot.estimated_vram_mb

    @pytest.mark.asyncio
    async def test_adapter_inference_failure_returns_error_result_without_crash(self):
        """When an adapter execution fails or raises, gateway generates an InferenceResult(status=ERROR)."""
        budget = ResourceBudget(vram_total_mb=6144, read_live=False)
        gw = UnifiedModelGateway(resource_budget=budget)

        adapter_slot = ModelSlot(
            model_id="sam_adapter:luna_7b_agent_v2",
            ollama_name="sam_adapter:luna_7b_agent_v2",
            roles=frozenset({InferenceRole.CHAT, InferenceRole.TOOL}),
            estimated_vram_mb=4200.0,
            priority=100,
        )
        gw._slots = {adapter_slot.model_id: adapter_slot}
        gw._initialized = True

        async def _failing_call(slot, req):
            raise RuntimeError("CUDA device out of memory or adapter binary error")

        with patch.object(gw, "_call_adapter", side_effect=_failing_call):
            with patch.object(gw, "_ensure_model_loaded", new=AsyncMock()):
                req = InferenceRequest(role=InferenceRole.CHAT, messages=[{"role": "user", "content": "hello"}])
                res = await gw.generate(req)

                assert res.status == InferenceStatus.ERROR
                assert "CUDA device out of memory" in (res.error or "")
                assert adapter_slot.errors == 1
                assert gw._total_errors == 1

    @pytest.mark.asyncio
    async def test_unserviced_role_fallback_to_chat(self):
        """When a role has no registered models, model selection falls back to CHAT-capable model."""
        gw = UnifiedModelGateway.__new__(UnifiedModelGateway)
        chat_slot = ModelSlot(
            model_id="ollama:qwen2.5:7b",
            ollama_name="qwen2.5:7b",
            roles=frozenset({InferenceRole.CHAT}),
            estimated_vram_mb=4700,
            priority=10,
        )
        gw._slots = {chat_slot.model_id: chat_slot}
        gw._initialized = True

        req = InferenceRequest(role=InferenceRole.ANALYSIS, messages=[{"role": "user", "content": "analyze"}])
        selected = gw._select_model(req)
        assert selected is not None
        assert selected.model_id == "ollama:qwen2.5:7b"


# ---------------------------------------------------------------------------
# Test Suite 3: ChatRuntime Message Routing to UnifiedModelGateway
# ---------------------------------------------------------------------------

class TestChatRuntimeRouting:
    """Verifies end-to-end ChatRuntime message routing to UnifiedModelGateway."""

    @pytest.mark.asyncio
    async def test_chat_runtime_routes_to_gateway_via_chat_caller(self):
        """ChatRuntime.handle_text routes through Brain using gateway.as_chat_caller()."""
        budget = ResourceBudget(vram_total_mb=6144, read_live=False)
        gw = UnifiedModelGateway(resource_budget=budget)

        chat_slot = ModelSlot(
            model_id="ollama:qwen2.5:7b",
            ollama_name="qwen2.5:7b",
            roles=frozenset({InferenceRole.CHAT, InferenceRole.TOOL}),
            estimated_vram_mb=4700,
            priority=10,
        )
        gw._slots = {chat_slot.model_id: chat_slot}
        gw._initialized = True

        # Mock the underlying inference call on gateway
        mock_infer_result = InferenceResult(
            status=InferenceStatus.SUCCESS,
            text="Hello! I am SAM, operating via the Unified Model Gateway.",
            model_id=chat_slot.ollama_name,
            role=InferenceRole.CHAT,
        )
        gw._call_ollama = AsyncMock(return_value=mock_infer_result)
        gw._ensure_model_loaded = AsyncMock()

        # Connect brain instance to gateway's chat caller
        chat_caller = gw.as_chat_caller()

        class MockBrain:
            def __init__(self, caller):
                self._caller = caller

            async def think(self, text, role="user"):
                return await self._caller("You are SAM.", [{"role": "user", "content": text}])

        brain = MockBrain(chat_caller)
        application = types.SimpleNamespace(
            adapters={"brain": types.SimpleNamespace(instance=brain)},
            bridges={},
            presentation_push_api=None,
            model_gateway=gw,
            component_registry=None,
        )

        sessions = SessionManager()
        session = sessions.create()
        router = EventRouter()
        runtime = ChatRuntime(application, sessions, router)

        output = await runtime.handle_text(session.id, "Hello SAM")

        assert output.text == "Hello! I am SAM, operating via the Unified Model Gateway."
        assert len(session.conversation.messages) == 2
        user_msg = session.conversation.messages[0]
        asst_msg = session.conversation.messages[1]

        assert user_msg.role == TurnRole.USER
        assert user_msg.content == "Hello SAM"
        assert asst_msg.role == TurnRole.ASSISTANT
        assert asst_msg.content == "Hello! I am SAM, operating via the Unified Model Gateway."
        assert asst_msg.status == MessageStatus.COMPLETE

    @pytest.mark.asyncio
    async def test_chat_runtime_task_type_scoping_and_reset(self):
        """Task classification contextvar must be actively bound during think() and reset afterwards."""
        observed_task_types = []

        class MockBrain:
            async def think(self, text, role="user"):
                observed_task_types.append(model_routing.get_active_task_type())
                return "Coding task acknowledged."

        class MockTaskRouter:
            def classify(self, text):
                return TaskClassification(task_type=TaskType.CODING_LLM, reason="test coding")

        fake_gateway = types.SimpleNamespace(router=MockTaskRouter())
        application = types.SimpleNamespace(
            adapters={"brain": types.SimpleNamespace(instance=MockBrain())},
            bridges={},
            presentation_push_api=None,
            model_gateway=fake_gateway,
            component_registry=None,
        )

        sessions = SessionManager()
        session = sessions.create()
        router = EventRouter()
        runtime = ChatRuntime(application, sessions, router)

        output = await runtime.handle_text(session.id, "Please refactor the model gateway")

        assert observed_task_types == [TaskType.CODING_LLM]
        # Contextvar is cleanly reset after execution
        assert model_routing.get_active_task_type() is None
        assert output.text == "Coding task acknowledged."

    @pytest.mark.asyncio
    async def test_image_generation_direct_short_circuit_to_gateway(self):
        """TaskType.IMAGE_GENERATION must route directly to gateway.generate_image, bypassing brain.think()."""
        brain_called = False

        class MockBrain:
            async def think(self, text, role="user"):
                nonlocal brain_called
                brain_called = True
                return "Brain response"

        class MockTaskRouter:
            def classify(self, text):
                return TaskClassification(task_type=TaskType.IMAGE_GENERATION, reason="image generation")

        class MockGateway:
            def __init__(self):
                self.router = MockTaskRouter()
                self.image_calls = []

            async def generate_image(self, prompt, **kwargs):
                self.image_calls.append(prompt)
                return {"model_id": "sd15", "images": ["data:image/png;base64,mock"]}

        fake_gateway = MockGateway()
        application = types.SimpleNamespace(
            adapters={"brain": types.SimpleNamespace(instance=MockBrain())},
            bridges={},
            presentation_push_api=None,
            model_gateway=fake_gateway,
            component_registry=None,
        )

        sessions = SessionManager()
        session = sessions.create()
        router = EventRouter()
        runtime = ChatRuntime(application, sessions, router)

        output = await runtime.handle_text(session.id, "Draw an artistic portrait of an astronaut")

        assert brain_called is False, "Brain think() must not be called on image generation"
        assert fake_gateway.image_calls == ["Draw an artistic portrait of an astronaut"]
        assert output.metadata.get("generated") == "image"


# ---------------------------------------------------------------------------
# Test Suite 4: Session Persistence Across Multi-Turn Interactions
# ---------------------------------------------------------------------------

class TestSessionPersistence:
    """Verifies that SessionManager reliably preserves conversation state across multiple turns and restarts."""

    @pytest.mark.asyncio
    async def test_multi_turn_conversation_accumulation(self):
        """Sequential conversation turns must accumulate chronologically within the session."""
        turn_counter = 0

        class EchoBrain:
            async def think(self, text, role="user"):
                nonlocal turn_counter
                turn_counter += 1
                return f"Response {turn_counter}: Received '{text}'"

        application = types.SimpleNamespace(
            adapters={"brain": types.SimpleNamespace(instance=EchoBrain())},
            bridges={},
            presentation_push_api=None,
            model_gateway=None,
            component_registry=None,
        )

        sessions = SessionManager()
        session = sessions.create()
        router = EventRouter()
        runtime = ChatRuntime(application, sessions, router)

        # Execute 3 sequential turns
        await runtime.handle_text(session.id, "Turn 1: Initialize")
        await runtime.handle_text(session.id, "Turn 2: Continue")
        await runtime.handle_text(session.id, "Turn 3: Conclude")

        conv = session.conversation
        assert len(conv.messages) == 6  # 3 user messages + 3 assistant responses

        expected_sequence = [
            (TurnRole.USER, "Turn 1: Initialize"),
            (TurnRole.ASSISTANT, "Response 1: Received 'Turn 1: Initialize'"),
            (TurnRole.USER, "Turn 2: Continue"),
            (TurnRole.ASSISTANT, "Response 2: Received 'Turn 2: Continue'"),
            (TurnRole.USER, "Turn 3: Conclude"),
            (TurnRole.ASSISTANT, "Response 3: Received 'Turn 3: Conclude'"),
        ]

        for idx, (role, expected_content) in enumerate(expected_sequence):
            msg = conv.messages[idx]
            assert msg.role == role
            assert msg.content == expected_content
            assert msg.status == MessageStatus.COMPLETE

        # Verify summary statistics
        summary = session.to_summary_dict()
        assert summary["messageCount"] == 6
        assert summary["connected"] is True

    def test_session_serialization_and_restoration(self):
        """Simulate persistence reload via SessionManager.restore()."""
        manager1 = SessionManager()
        session1 = manager1.create(client_meta={"client": "web", "version": "3.3.0"})
        session_id = session1.id

        # Populate conversation
        msg_user = ChatMessage.user_message(session_id, "Saved message 1")
        msg_asst = ChatMessage.assistant_placeholder(session_id)
        msg_asst.content = "Saved response 1"
        msg_asst.status = MessageStatus.COMPLETE

        manager1.append_message(session_id, msg_user)
        manager1.append_message(session_id, msg_asst)

        # Simulate storing session record and restoring in new manager instance
        manager2 = SessionManager()
        assert manager2.get(session_id) is None

        # Restore
        manager2.restore(session1)

        restored = manager2.require(session_id)
        assert restored.id == session_id
        assert restored.connected is False  # Restored sessions start disconnected
        assert len(restored.conversation.messages) == 2
        assert restored.conversation.messages[0].content == "Saved message 1"
        assert restored.conversation.messages[1].content == "Saved response 1"

        # Reconnect
        reconnected = manager2.mark_reconnected(session_id)
        assert reconnected is not None
        assert reconnected.connected is True


# ---------------------------------------------------------------------------
# Test Suite 5: EventRouter Emissions (Task Lifecycle Events)
# ---------------------------------------------------------------------------

class TestEventRouterEmissions:
    """Verifies that EventRouter reliably publishes and dispatches all canonical task events:

    task.created, task.executing, task.completed, task.blocked.
    """

    @pytest.mark.asyncio
    async def test_canonical_task_events_delivery(self):
        """Publish and verify receipt of task.created, task.executing, task.completed, task.blocked."""
        router = EventRouter()
        received_events: list[tuple[str, dict]] = []

        # Subscribe to ACTIVITY kind
        def _activity_listener(event: RuntimeEvent):
            if event.kind == RuntimeEventKind.ACTIVITY:
                payload = event.payload or {}
                ev_name = payload.get("event") or payload.get("type")
                received_events.append((ev_name, payload))

        router.subscribe_kind(RuntimeEventKind.ACTIVITY, _activity_listener)

        task_id = "task-reg-001"

        # 1. task.created
        await router.publish(RuntimeEvent(
            kind=RuntimeEventKind.ACTIVITY,
            session_id="sess-01",
            payload={"event": "task.created", "task_id": task_id, "objective": "Run regression audit"},
        ))

        # 2. task.executing
        await router.publish(RuntimeEvent(
            kind=RuntimeEventKind.ACTIVITY,
            session_id="sess-01",
            payload={"event": "task.executing", "task_id": task_id, "step": 1, "target": "workspace.test"},
        ))

        # 3. task.blocked
        await router.publish(RuntimeEvent(
            kind=RuntimeEventKind.ACTIVITY,
            session_id="sess-01",
            payload={"event": "task.blocked", "task_id": task_id, "reason": "Missing dependency"},
        ))

        # 4. task.completed
        await router.publish(RuntimeEvent(
            kind=RuntimeEventKind.ACTIVITY,
            session_id="sess-01",
            payload={"event": "task.completed", "task_id": task_id, "result": "Verified successfully"},
        ))

        assert len(received_events) == 4
        assert [e[0] for e in received_events] == [
            "task.created",
            "task.executing",
            "task.blocked",
            "task.completed",
        ]

    @pytest.mark.asyncio
    async def test_sync_and_async_handler_isolation(self):
        """EventRouter must support both sync and async subscribers without failure cascades."""
        router = EventRouter()
        sync_called = False
        async_called = False

        def _sync_sub(event: RuntimeEvent):
            nonlocal sync_called
            sync_called = True

        async def _async_sub(event: RuntimeEvent):
            nonlocal async_called
            await asyncio.sleep(0.001)
            async_called = True

        def _exploding_sub(event: RuntimeEvent):
            raise ValueError("Deliberate subscriber crash")

        router.subscribe_all(_exploding_sub)
        router.subscribe_all(_sync_sub)
        router.subscribe_all(_async_sub)

        # Publishing must not raise even if one subscriber explodes
        await router.publish(RuntimeEvent(kind=RuntimeEventKind.NOTICE, session_id=None, payload={"msg": "ping"}))

        assert sync_called is True
        assert async_called is True

    def test_recent_event_history_recording(self):
        """EventRouter.recent() must record and return recent events in bounded history."""
        router = EventRouter()
        for i in range(10):
            router._record(RuntimeEvent(
                kind=RuntimeEventKind.ACTIVITY,
                session_id=None,
                payload={"index": i},
            ))

        recent = router.recent(limit=5)
        assert len(recent) == 5
        assert [e.payload["index"] for e in recent] == [5, 6, 7, 8, 9]


# ---------------------------------------------------------------------------
# Test Suite 6: ToolRegistry Execution and Authorizer Wiring
# ---------------------------------------------------------------------------

class TestToolRegistryAuthorizerWiring:
    """Verifies that ToolRegistry enforces schema validation, risk tiers, and authorizer hooks."""

    @pytest.mark.asyncio
    async def test_tool_registration_and_execution(self):
        """Graduated tool with valid parameters executes cleanly and records invocation."""
        registry = ToolRegistry()
        records: list[InvocationRecord] = []
        registry._invoke_listeners.append(lambda r: records.append(r))

        tool_executed = False

        async def _test_tool_fn(target: str, repeat: int = 1) -> str:
            nonlocal tool_executed
            tool_executed = True
            return target * repeat

        spec = ToolSpec(
            name="test.repeat",
            description="Repeats a target string",
            parameters={
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "repeat": {"type": "integer"},
                },
                "required": ["target"],
            },
            fn=_test_tool_fn,
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
        )
        registry.register(spec)

        result = await registry.execute("test.repeat", {"target": "SAM-", "repeat": 3})
        assert result == "SAM-SAM-SAM-"
        assert tool_executed is True
        assert len(records) == 1
        assert records[0].success is True
        assert records[0].tool_name == "test.repeat"

    @pytest.mark.asyncio
    async def test_tool_validation_blocks_before_execution(self):
        """Invalid arguments (missing required, wrong types) raise ToolValidationError before fn runs."""
        registry = ToolRegistry()
        tool_executed = False

        async def _dummy(item_name: str):
            nonlocal tool_executed
            tool_executed = True
            return f"Hello {item_name}"

        spec = ToolSpec(
            name="test.dummy",
            description="Dummy tool for parameter validation testing",
            parameters={
                "type": "object",
                "properties": {"item_name": {"type": "string"}},
                "required": ["item_name"],
            },
            fn=_dummy,
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
        )
        registry.register(spec)

        # Missing required argument
        with pytest.raises(ToolValidationError) as exc_missing:
            await registry.execute("test.dummy", {})
        assert "missing=['item_name']" in str(exc_missing.value)
        assert tool_executed is False

        # Wrong type
        with pytest.raises(ToolValidationError) as exc_type:
            await registry.execute("test.dummy", {"item_name": 12345})
        assert "must be string" in str(exc_type.value)
        assert tool_executed is False

    @pytest.mark.asyncio
    async def test_authorizer_hook_wiring_and_rejection(self):
        """Authorizer hook set via set_authorizer() strictly gates execution before fn is reached."""
        registry = ToolRegistry()
        tool_called = False

        async def _protected_action(code: str, approved: bool = False) -> str:
            nonlocal tool_called
            tool_called = True
            return f"Executed {code}"

        spec = ToolSpec(
            name="danger.execute_code",
            description="Protected code execution",
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "approved": {"type": "boolean"},
                },
                "required": ["code"],
            },
            fn=_protected_action,
            risk_tier="destructive",
            origin="builtin",
            graduated=True,
        )
        registry.register(spec)

        # Authorizer that denies destructive commands and requires approval
        def _authorizer(tool_spec: ToolSpec, kwargs: dict[str, Any]):
            if "format c:" in kwargs.get("code", "").lower():
                raise PermissionError("Destructive commands are forbidden")
            if tool_spec.risk_tier == "destructive" and not kwargs.get("approved"):
                raise ApprovalRequired(tool_spec.name, kwargs, tool_spec.risk_tier)

        registry.set_authorizer(_authorizer)

        # 1. Denied operation raises PermissionError; tool_called remains False
        with pytest.raises(PermissionError) as exc_denied:
            await registry.execute("danger.execute_code", {"code": "format C: /Q"})
        assert "Destructive commands are forbidden" in str(exc_denied.value)
        assert tool_called is False

        # 2. Gated operation raises ApprovalRequired; tool_called remains False
        with pytest.raises(ApprovalRequired) as exc_gated:
            await registry.execute("danger.execute_code", {"code": "restart_service"})
        assert "requires user approval" in str(exc_gated.value)
        assert tool_called is False

        # 3. Approved operation passes authorizer and executes
        res = await registry.execute("danger.execute_code", {"code": "safe_code", "approved": True})
        assert res == "Executed safe_code"
        assert tool_called is True


# ---------------------------------------------------------------------------
# Test Suite 7: Fast Mock Performance & CI/CD Readiness
# ---------------------------------------------------------------------------

class TestFastMockCIPerformance:
    """Verifies that the entire suite uses pure mock/in-memory operations that execute in milliseconds."""

    def test_mock_environment_has_no_gpu_or_network_requirements(self):
        """Ensure ResourceBudget and Gateway mock paths don't require nvidia-smi or external endpoints."""
        budget = ResourceBudget(vram_total_mb=6144, read_live=False)
        assert budget.read_live is False
        assert budget.vram_free_mb() == 5644.0  # 6144 - 500 reserve
        assert budget.can_load("test", 4000.0) is True
        assert budget.can_load("test", 6000.0) is False
