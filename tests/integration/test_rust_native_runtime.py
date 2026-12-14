"""Integration tests for the Rust sam_native extension and SAM runtime bridge."""
from __future__ import annotations

import asyncio
import os
import sys
import urllib.request
from pathlib import Path

import pytest

from agent_system.execution_policy import ApprovalRequired
from runtime import native_bridge
from runtime.events.router import EventRouter
from runtime.orchestrator.bootstrap import start_runtime, stop_runtime

ROOT = Path(__file__).resolve().parent.parent.parent


def _ollama_live() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def test_native_extension_system_process_window_and_cancel(tmp_path: Path):
    assert native_bridge.is_native_available()

    health = native_bridge.get_system_health()
    assert health is not None
    assert health["cpu_cores"] >= 1
    assert health["ram_total_gb"] > 0

    procs = native_bridge.list_processes(limit=10, sort_by="ram")
    assert procs and len(procs) <= 10
    self_proc = native_bridge.inspect_process(os.getpid())
    assert self_proc is not None and self_proc["pid"] == os.getpid()

    with pytest.raises(PermissionError):
        native_bridge.terminate_process(os.getpid())

    wins = native_bridge.list_windows(limit=15)
    assert isinstance(wins, list)
    _active = native_bridge.get_active_window()

    # Cancellable command & search
    target = tmp_path / "rust_probe_file.txt"
    target.write_text("native rust search probe", encoding="utf-8")
    hits = native_bridge.search_files(str(tmp_path), "rust_probe_file", include_content=False)
    assert hits and len(hits) == 1

    tok = native_bridge.new_cancel_token()
    tok.cancel()
    cancelled_hits = native_bridge.search_files(str(tmp_path), "rust_probe_file", cancel_token=tok)
    assert cancelled_hits == []

    cmd_out = native_bridge.run_command(sys.executable, ["-c", "print('PY_RUST_CMD_OK')"], timeout_ms=5000)
    assert cmd_out["exit_code"] == 0
    assert "PY_RUST_CMD_OK" in cmd_out["stdout"]


@pytest.mark.asyncio
async def test_native_runtime_bridge_pumps_fs_events_into_event_router(tmp_path: Path):
    router = EventRouter()
    seen = []
    router.subscribe_all(lambda ev: seen.append(ev))

    bridge = native_bridge.NativeRuntimeBridge(event_capacity=128, poll_interval_ms=250)
    assert bridge.start(router, watch_paths=(str(tmp_path),))
    try:
        (tmp_path / "live_event.txt").write_text("hello", encoding="utf-8")
        for _ in range(15):
            await asyncio.sleep(0.15)
            if any((ev.payload or {}).get("event") == "native.fs.changed" for ev in seen):
                break
        events = [(ev.payload or {}).get("event") for ev in seen]
        assert "native.runtime.started" in events
        assert "native.fs.changed" in events
        st = bridge.status()
        assert st["running"] is True
        assert str(tmp_path) in st["watched_dirs"]
    finally:
        await bridge.stop()
        assert bridge.status()["running"] is False


@pytest.mark.asyncio
async def test_native_tools_and_permission_enforcement_in_sam_runtime():
    ctx = await start_runtime(application_root=ROOT, warm_up_embeddings=False)
    try:
        assert ctx.native_runtime is not None
        assert ctx.native_runtime.status()["running"] is True

        reg = (ctx.application.agent_system_components or {}).get("registry")
        assert reg.get("system.active_window") is not None
        assert reg.get("system.windows") is not None
        assert reg.get("system.terminate_process") is not None

        wins = await reg.invoke("system.windows", limit=5)
        assert isinstance(wins, list)
        _aw = await reg.invoke("system.active_window")

        # PermissionEngine must gate system.terminate_process
        with pytest.raises(ApprovalRequired):
            await reg.invoke("system.terminate_process", pid=999999)

        if _ollama_live():
            s = ctx.sessions.create()
            reply = await ctx.chat.handle_text(
                s.id,
                "Use system.windows to list up to 3 open desktop windows and name one of them.",
            )
            assert reply.text
    finally:
        await stop_runtime(ctx)
