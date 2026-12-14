"""Regression tests for Phase 7 Wave 1 & Wave 2 forensic recovery repairs."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_system.execution_policy import ApprovalRequired, ExecutionPolicy
from memory.core.memory_core import MemoryCore
from runtime.chat.runtime import ChatRuntime
from runtime.events.router import EventRouter
from runtime.session.manager import SessionManager
from runtime.ui_bridge.protocol import CLIENT_MESSAGE_TYPES
from security.permission_engine import PermissionEngine


def test_client_message_types_includes_cancel_generation() -> None:
    assert "cancel_generation" in CLIENT_MESSAGE_TYPES


def test_memory_core_shutdown_is_idempotent(tmp_path: Path) -> None:
    db_path = str(tmp_path / "memory.db")
    core = MemoryCore(db_path=db_path)
    core.initialize()
    core.shutdown()
    # Second shutdown (as triggered by ComponentRegistry after MemoryManager.close())
    core.shutdown()


def test_memory_core_shutdown_handles_externally_closed_persistence(tmp_path: Path) -> None:
    db_path = str(tmp_path / "memory.db")
    core = MemoryCore(db_path=db_path)
    core.initialize()
    assert core._persistence is not None
    core._persistence.close()
    core.shutdown()


@pytest.mark.asyncio
async def test_chat_runtime_approval_syncs_permission_engine_and_preserves_context() -> None:
    from brain.executive.turn_context import recent_turns

    perm = PermissionEngine()
    exec_policy = ExecutionPolicy()
    registry = SimpleNamespace(_execution_policy=exec_policy)

    calls = 0
    observed_turns_on_resume = None

    class FakeBrain:
        async def think(self, text: str, role: str = "user") -> str:
            nonlocal calls, observed_turns_on_resume
            calls += 1
            if calls == 1:
                raise ApprovalRequired("hand.write_file", {"path": "x.txt"}, "destructive")
            observed_turns_on_resume = recent_turns()
            assert "hand.write_file" in perm.task_approved_tools
            return "File written."

    fake_brain = FakeBrain()
    app = SimpleNamespace(
        brain=fake_brain,
        adapters={"brain": SimpleNamespace(instance=fake_brain)},
        agent_system_components={"registry": registry},
    )
    sessions = SessionManager()
    session = sessions.create()
    router = EventRouter()
    chat = ChatRuntime(app, sessions, router)
    chat.permission_engine = perm

    out1 = await chat.handle_text(session.id, "create x.txt")
    assert "Approval required" in out1.text or "yes" in out1.text.lower()

    out2 = await chat.handle_text(session.id, "yes")
    assert out2.text == "File written."
    assert calls == 2
    assert "hand.write_file" not in perm.task_approved_tools
    assert observed_turns_on_resume is not None


def test_compose_shutdown_drains_llm_lifecycle_stop() -> None:
    from application.composition import compose

    stopped = False

    class FakeLifecycle:
        async def stop(self) -> None:
            nonlocal stopped
            stopped = True

    app = SimpleNamespace(
        plugin_manager=None,
        component_registry=SimpleNamespace(shutdown=lambda: []),
        bridges={},
        model_orchestrator_llm_lifecycle=FakeLifecycle(),
        model_ecosystem=None,
    )
    compose.shutdown(app)
    assert stopped is True


@pytest.mark.asyncio
async def test_telemetry_does_not_fabricate_gpu_when_nvidia_smi_missing(monkeypatch) -> None:
    import json
    import shutil
    from runtime.ui_bridge.connection import ConnectionHandler

    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    sent: list[dict] = []

    async def fake_send(raw: str) -> None:
        sent.append(json.loads(raw))

    sessions = SessionManager()
    ctx = SimpleNamespace(
        sessions=sessions,
        router=EventRouter(),
        application=SimpleNamespace(llm_router=None),
        permission_engine=None,
        task_engine=None,
    )
    conn = ConnectionHandler(ctx, fake_send)
    await conn._handle_get_telemetry({})
    assert len(sent) == 1
    payload = sent[0]["payload"]
    assert payload["gpu_available"] is False
    assert payload["vram_total"] == 0
    assert payload["gpu_name"] == "GPU unavailable"


@pytest.mark.asyncio
async def test_run_command_triggers_tts_when_voice_enabled() -> None:
    import asyncio
    from runtime.models.voice import VoiceMode
    from runtime.ui_bridge.connection import ConnectionHandler

    spoken: list[str] = []

    class FakeVoice:
        async def speak(self, session_id: str, text: str) -> None:
            spoken.append(text)

    class FakeChat:
        async def handle_text(self, session_id: str, text: str, attachments=None):
            return SimpleNamespace(text="Command completed.")

    sessions = SessionManager()
    ctx = SimpleNamespace(
        sessions=sessions,
        router=EventRouter(),
        chat=FakeChat(),
        voice_runtime=FakeVoice(),
    )

    async def fake_send(_raw: str) -> None:
        pass

    conn = ConnectionHandler(ctx, fake_send)
    conn.session.voice.mode = VoiceMode.CONTINUOUS
    await conn._handle_run_command({"command": "/status"})
    await asyncio.sleep(0.05)
    assert spoken == ["Command completed."]


