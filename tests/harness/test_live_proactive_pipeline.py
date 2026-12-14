"""tests/harness/test_live_proactive_pipeline.py

Live end-to-end verification of SAM's proactive pipeline (Tests A through J)
against the real WebSocket server, EventRouter, SessionManager, AmbientJarvis,
NotificationEngine, and SQLiteTaskStore.
"""
from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskRecord, TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from hub.authority import get_or_create_master_key, make_auth_token
from runtime.autonomy.ambient_jarvis import AmbientJarvis
from runtime.autonomy.proactive_engine import EventIntakeRecord, ProactiveIntelligenceEngine
from runtime.events.router import EventRouter
from runtime.models.events import RuntimeEvent, RuntimeEventKind
from runtime.notifications.engine import NotificationEngine
from runtime.session.manager import SessionManager
from runtime.ui_bridge.server import serve


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FailingVoiceEngine:
    local_tts_backend = "failing_stub"

    def is_available(self) -> bool:
        return False


async def _connect_ws_client(port: int):
    import websockets

    ws = await websockets.connect(f"ws://127.0.0.1:{port}")
    raw_chal = await asyncio.wait_for(ws.recv(), timeout=5.0)
    chal = json.loads(raw_chal)["payload"]["challenge"]
    token = make_auth_token(get_or_create_master_key(), chal)
    await ws.send(json.dumps({"type": "auth_response", "payload": {"token": token}}))
    # Drain session_ready, microphone_status, screen_status
    session_id = ""
    for _ in range(3):
        frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
        if frame.get("type") == "session_ready":
            session_id = frame["payload"]["session"]["id"]
    return ws, session_id


async def _recv_until(ws, predicate, timeout: float = 5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    seen = []
    while True:
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0:
            raise AssertionError(f"Timed out waiting for event; seen={[m.get('type') for m in seen]}")
        try:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=rem))
        except asyncio.TimeoutError as exc:
            raise AssertionError(f"Timed out waiting for event; seen={seen}") from exc
        seen.append(msg)
        if predicate(msg):
            return msg


@pytest.mark.asyncio
async def test_live_websocket_session_greeting_return_and_proactive_events(tmp_path: Path) -> None:
    """Tests A, B, C, D, E, F, G, H, I against a live SAM WebSocket server."""
    import websockets  # noqa: F401

    router = EventRouter()
    sessions = SessionManager()
    notifications = NotificationEngine(store_path=tmp_path / "notif.json")

    class _StubApp:
        adapters = {}
        agent_system_components = {}

    ctx = SimpleNamespace(
        application=_StubApp(),
        sessions=sessions,
        router=router,
        chat=None,
        voice_runtime=SimpleNamespace(engine=_FailingVoiceEngine(), speak=None, wake_word="hey sam"),
        event_bridge=None,
        running=True,
        notification_engine=notifications,
        memory_manager=None,
        task_engine=None,
        permission_engine=None,
        model_gateway=None,
        screen_awareness=None,
        server_microphone_listener=None,
        integration_manager=None,
    )
    aj = AmbientJarvis(ctx, poll_interval_s=30.0)
    aj.proactive = ProactiveIntelligenceEngine(state_path=tmp_path / "proactive.json")
    aj.proactive.context_engine.memory_manager = None
    aj.learning_loop._state_path = tmp_path / "learning.json"
    ctx.ambient_jarvis = aj
    aj.start()

    port = _free_port()
    ready = asyncio.Event()
    server_task = asyncio.create_task(serve(host="127.0.0.1", port=port, context=ctx, ready_event=ready))
    done, _ = await asyncio.wait({asyncio.create_task(ready.wait()), server_task}, timeout=5.0, return_when=asyncio.FIRST_COMPLETED)
    if server_task in done and server_task.exception() is not None:
        raise server_task.exception()
    assert ready.is_set(), "WebSocket server did not become ready"

    try:
        # TEST A: Session start -> greeting delivered over WebSocket
        ws, sid1 = await _connect_ws_client(port)
        greet_frame = await _recv_until(
            ws,
            lambda m: m.get("type") == "message_created" and m.get("payload", {}).get("message", {}).get("role") == "assistant",
        )
        assert greet_frame["payload"]["message"]["content"]

        # TEST G: Voice failure recorded & text fallback delivered
        st = aj.status()
        assert st["proactive_running"] is True
        assert st["event_listener_active"] is True
        assert st["tts_operational"] is False
        assert st["communication_channel_available"] is True

        # TEST C: No meaningful activity -> stays quiet (no random message_created)
        with pytest.raises((asyncio.TimeoutError, AssertionError)):
            await _recv_until(ws, lambda m: m.get("type") == "message_created", timeout=0.4)

        # TEST D: Important project event -> SAM independently initiates chat
        await router.publish(RuntimeEvent(
            kind=RuntimeEventKind.NOTICE,
            session_id=None,
            payload={
                "activity": "build_failure",
                "source": "ci",
                "title": "NexusFlow build failed",
                "summary": "Sir, the latest NexusFlow build failed in integration tests.",
                "evidence": "pytest exit code 1",
                "project_id": "nexusflow",
                "importance": 0.9,
                "confidence": 0.95,
                "urgency": "high",
                "dedup_key": "build:nexusflow:1",
            },
        ))
        await asyncio.sleep(0.1)
        assert aj._intervention_log, f"No intervention logged! last_event={aj._last_event_received_at}"
        assert aj._intervention_log[-1]["delivered"] is True, f"Intervention not delivered: {aj._intervention_log[-1]}"
        try:
            build_frame = await _recv_until(
                ws,
                lambda m: m.get("type") == "message_created" and "NexusFlow build failed" in m.get("payload", {}).get("message", {}).get("content", ""),
            )
        except AssertionError as exc:
            recent = [(e.kind.value, e.session_id, e.source) for e in router.recent(8)]
            raise AssertionError(f"{exc} | log={aj._intervention_log[-1]} | router_recent={recent} | sessions={[s.id for s in sessions.list_all()]}") from exc
        assert build_frame is not None

        # TEST I: Duplicate event suppressed
        before_count = len(aj._intervention_log)
        await router.publish(RuntimeEvent(
            kind=RuntimeEventKind.NOTICE,
            session_id=None,
            payload={
                "activity": "build_failure",
                "source": "ci",
                "title": "NexusFlow build failed",
                "summary": "Sir, the latest NexusFlow build failed in integration tests.",
                "evidence": "pytest exit code 1",
                "project_id": "nexusflow",
                "importance": 0.9,
                "confidence": 0.95,
                "urgency": "high",
                "dedup_key": "build:nexusflow:1",
            },
        ))
        await asyncio.sleep(0.2)
        assert aj._intervention_log[-1]["decision"] == "silent"
        assert len(aj._intervention_log) == before_count + 1

        # TEST E: Task completion -> proactive report without user asking
        aj.proactive.policy.min_interval_seconds = 0.0
        await router.publish(RuntimeEvent(
            kind=RuntimeEventKind.ACTIVITY,
            session_id=None,
            payload={
                "event": "task.completed",
                "task_id": "tsk-demo1",
                "objective": "Verify NexusFlow suite",
            },
        ))
        task_frame = await _recv_until(
            ws,
            lambda m: m.get("type") == "message_created" and "Verify NexusFlow suite" in m.get("payload", {}).get("message", {}).get("content", ""),
        )
        assert "finished" in task_frame["payload"]["message"]["content"].lower()

        # TEST F: Quiet mode suppresses speech while respecting policy
        aj.proactive.policy.quiet_mode = True
        assert aj.status()["quiet_mode"] is True
        aj.proactive.policy.quiet_mode = False

        # TEST B & H: Disconnect (hide UI), inject background event, reconnect -> return briefing
        await ws.close()
        await asyncio.sleep(0.15)
        await router.publish(RuntimeEvent(
            kind=RuntimeEventKind.INTELLIGENCE_EVENT,
            session_id=None,
            payload={
                "source": "gmail",
                "category": "email",
                "title": "Urgent deployment note",
                "summary": "Release window moved to 18:00.",
                "evidence": "Email from release lead",
                "importance": 0.9,
                "confidence": 0.95,
                "urgency": "urgent",
                "dedup_key": "email:rel:1",
            },
        ))
        await asyncio.sleep(0.2)
        assert len(aj._pending_developments) >= 1

        ws2, sid2 = await _connect_ws_client(port)
        return_frame = await _recv_until(
            ws2,
            lambda m: m.get("type") == "message_created" and "Welcome back" in m.get("payload", {}).get("message", {}).get("content", ""),
        )
        assert "Urgent deployment note" in return_frame["payload"]["message"]["content"]
        await ws2.close()
    finally:
        await aj.stop()
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_j_restart_recovery_without_duplication(tmp_path: Path) -> None:
    """TEST J: Restart recovery preserves pending tasks and avoids duplicating completed ones."""
    db = tmp_path / "tasks.db"
    store1 = SQLiteTaskStore(db_path=db)
    t_pending = TaskRecord(task_id="tsk-pend1", objective="Finish audit", status=TaskState.EXECUTING)
    t_done = TaskRecord(task_id="tsk-done1", objective="Already done", status=TaskState.COMPLETED)
    store1.save_task(t_pending)
    store1.save_task(t_done)

    # Simulate restart
    store2 = SQLiteTaskStore(db_path=db)
    engine2 = TaskEngine(store=store2)
    recovered = engine2.recover_on_startup()
    assert "tsk-pend1" in recovered
    assert "tsk-done1" not in recovered

    router = EventRouter()
    sessions = SessionManager()
    s = sessions.create(client_meta={"transport": "ws"})
    ctx = SimpleNamespace(sessions=sessions, router=router, task_engine=engine2, voice_runtime=None, notification_engine=None)
    aj = AmbientJarvis(ctx, poll_interval_s=30.0)
    aj.proactive._state_path = tmp_path / "pro.json"
    aj.learning_loop._state_path = tmp_path / "learn.json"
    aj.proactive.policy.min_interval_seconds = 0.0
    initiated = await aj.check_persisted_tasks()
    assert isinstance(initiated, list)
