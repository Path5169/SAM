"""End-to-end workflow and lifecycle verification tests for SAM."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_system.execution_policy import ApprovalRequired
from agent_system.registry import ToolRegistry, ToolSpec
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.models import TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from integrations.manager import IntegrationManager
from runtime.orchestrator.bootstrap import start_runtime, stop_runtime
from security.credential_vault import CredentialVault
from security.permission_engine import PermissionEngine


class _FakeResp:
    def __init__(self, payload: dict, status: int = 200):
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._raw if n < 0 else self._raw[:n]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.mark.asyncio
async def test_e2e_startup_and_graceful_shutdown():
    """Verify full SAM runtime boots and shuts down cleanly without hanging."""
    ctx = await start_runtime(
        application_root=Path(__file__).resolve().parents[3],
    )
    try:
        assert ctx.application is not None
        assert ctx.chat is not None
        assert ctx.model_gateway is not None
        assert ctx.permission_engine is not None
        assert ctx.integration_manager is not None
        # Single shared UnifiedModelGateway between Brain and RuntimeContext
        assert ctx.application.model_gateway is ctx.model_gateway
    finally:
        await stop_runtime(ctx)


@pytest.mark.asyncio
async def test_e2e_google_approval_execution_and_verification(tmp_path: Path):
    """Verify full chain: TaskEngine -> PermissionEngine -> ApprovalRequired -> approve -> Calendar create + readback verify."""
    vault = CredentialVault(vault_path=tmp_path / "vault.json", audit_path=tmp_path / "audit.log")
    mgr = IntegrationManager(vault=vault, state_path=tmp_path / "state.json", feed_path=tmp_path / "feed.json")
    pe = PermissionEngine()
    reg = ToolRegistry()
    reg.set_authorizer(pe.authorize)
    reg.register(ToolSpec(
        name="calendar.create_event",
        description="Create Google Calendar event",
        parameters={
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "start_iso": {"type": "string"},
                "end_iso": {"type": "string"},
            },
            "required": ["summary", "start_iso", "end_iso"],
        },
        fn=lambda summary, start_iso, end_iso: mgr.create_calendar_event(
            summary=summary, start_iso=start_iso, end_iso=end_iso
        ),
        risk_tier="destructive",
        verification_required=True,
    ))

    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    engine = TaskEngine(store=store, tool_registry=reg, permission_engine=pe)
    task = engine.create_task(
        objective="Schedule architecture review",
        plan={
            "steps": [
                {
                    "step_id": "s1",
                    "action_type": "tool",
                    "target": "calendar.create_event",
                    "parameters": {
                        "summary": "Architecture Review",
                        "start_iso": "2026-12-16T10:00:00Z",
                        "end_iso": "2026-12-16T11:00:00Z",
                    },
                }
            ]
        },
    )

    def fake_urlopen(req, timeout=12):
        if "calendars/primary/events?maxResults=1" in req.full_url:
            return _FakeResp({"items": []})
        if req.get_method() == "POST":
            return _FakeResp({"id": "evt_e2e_1", "summary": "Architecture Review"})
        return _FakeResp({
            "id": "evt_e2e_1",
            "summary": "Architecture Review",
            "start": {"dateTime": "2026-12-16T10:00:00Z"},
            "end": {"dateTime": "2026-12-16T11:00:00Z"},
        })

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        await mgr.connect(
            "google_calendar",
            {"oauth_token": "tok_e2e"},
            granted_scopes=["calendar.events.read", "calendar.events.write"],
        )
        paused = await engine.execute_task(task.task_id)
        assert paused.status == TaskState.AWAITING_APPROVAL
        assert paused.metadata["pending_approval"]["tool"] == "calendar.create_event"

        engine.approve_task(task.task_id, approver="owner")
        completed = await engine.execute_task(task.task_id)
        assert completed.status == TaskState.COMPLETED, f"Task failed: {completed.error}"
        assert "evt_e2e_1" in (completed.observed_result or "")
        assert any(e.get("passed") is True for e in completed.evidence)
