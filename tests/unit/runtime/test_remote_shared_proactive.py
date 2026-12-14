"""Unit tests for Phase 5 (Remote Execution), Phase 7 (Shared Context), Phase 8 (Proactive Bridge)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_system.workspace_policy import WorkspacePolicy
from autonomy.task_engine.engine import TaskEngine
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from runtime.autonomy.device_event_bridge import process_device_event
from runtime.autonomy.proactive_engine import ProactiveIntelligenceEngine
from runtime.notifications.engine import NotificationEngine
from runtime.remote_control.executor import RemoteLaptopExecutor
from runtime.session.persistent_store import PersistentSessionStore
from security.permission_engine import AutonomyMode, PermissionEngine


@pytest.mark.asyncio
async def test_remote_executor_filesystem_and_verification(tmp_path: Path):
    policy = WorkspacePolicy(allowed_roots=(tmp_path,))
    pe = PermissionEngine(workspace_policy=policy, autonomy_mode=AutonomyMode.AUTO)
    te = TaskEngine(store=SQLiteTaskStore(tmp_path / "tasks.db"), permission_engine=pe)
    ctx = SimpleNamespace(permission_engine=pe, task_engine=te)
    exe = RemoteLaptopExecutor(ctx)

    # Create folder + write file + read file + browse
    r_mkdir = await exe.execute("create_folder", {"path": str(tmp_path / "proj")})
    assert r_mkdir.ok and r_mkdir.verified

    target_file = tmp_path / "proj" / "hello.txt"
    r_write = await exe.execute("write_file", {"path": str(target_file), "content": "hello sam"})
    assert r_write.ok and r_write.verified

    r_read = await exe.execute("read_file", {"path": str(target_file)})
    assert r_read.ok and r_read.data["content"] == "hello sam"

    r_browse = await exe.execute("browse_directory", {"path": str(tmp_path / "proj")})
    assert r_browse.ok and any(e["name"] == "hello.txt" for e in r_browse.data["entries"])

    # Out-of-workspace path denied
    r_escape = await exe.execute("read_file", {"path": r"C:\Windows\System32\drivers\etc\hosts"})
    assert not r_escape.ok


@pytest.mark.asyncio
async def test_remote_executor_git_inspection(tmp_path: Path):
    repo = tmp_path / "NexusFlow"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    (repo / "README.md").write_text("# NexusFlow\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=repo, check=True, capture_output=True)

    policy = WorkspacePolicy(allowed_roots=(tmp_path,))
    pe = PermissionEngine(workspace_policy=policy)
    ctx = SimpleNamespace(permission_engine=pe, task_engine=None)
    exe = RemoteLaptopExecutor(ctx)

    res = await exe.execute("inspect_project_git", {"project": "NexusFlow"})
    assert res.ok and res.verified
    assert "initial commit" in res.data["recent_commits"]


@pytest.mark.asyncio
async def test_remote_executor_desktop_action_honest_when_locked(tmp_path: Path):
    policy = WorkspacePolicy(allowed_roots=(tmp_path,))
    pe = PermissionEngine(workspace_policy=policy)
    ctx = SimpleNamespace(permission_engine=pe, task_engine=None)
    mock_client = MagicMock()
    mock_client.call = AsyncMock(return_value={"ok": False, "error": "desktop_locked_or_unavailable"})
    exe = RemoteLaptopExecutor(ctx, session_client=mock_client)

    res = await exe.execute("open_application", {"app": "vscode"})
    assert not res.ok
    assert res.verified is False
    assert res.error == "desktop_locked_or_unavailable"


def test_persistent_shared_session_store_deduplication(tmp_path: Path):
    store = PersistentSessionStore(tmp_path / "sessions.db")
    ok1, eid = store.append_turn(role="user", content="Finish NexusFlow", event_id="evt_1", source_surface="mobile")
    ok2, eid2 = store.append_turn(role="user", content="Finish NexusFlow", event_id="evt_1", source_surface="mobile")
    assert ok1 is True
    assert ok2 is False
    assert eid == eid2

    turns = store.get_recent_turns(limit=10)
    assert len(turns) == 1
    assert turns[0]["source_surface"] == "mobile"
    assert turns[0]["content"] == "Finish NexusFlow"


@pytest.mark.asyncio
async def test_device_event_bridge_dedup_and_notification(tmp_path: Path):
    proactive = ProactiveIntelligenceEngine()
    notif = NotificationEngine(store_path=tmp_path / "notifs.json")
    ctx = SimpleNamespace(
        ambient_jarvis=SimpleNamespace(proactive=proactive),
        notification_engine=notif,
    )
    payload = {
        "device_id": "phone_1",
        "event_type": "call_ringing",
        "app_package": "com.android.dialer",
        "title": "Incoming Call",
        "text": "Alex calling",
    }
    res1 = await process_device_event(ctx, payload)
    assert res1["accepted"] is True

    # Duplicate within dedup window is suppressed
    res2 = await process_device_event(ctx, payload)
    assert res2["accepted"] is False
    assert res2["deduplicated"] is True
