"""Unit tests for Phase 1: Desktop Background Runtime & Interactive Session Agent."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from runtime.background.hardware_monitor import check_ollama_health, collect_hardware_telemetry
from runtime.background.supervisor import BackgroundSupervisor
from runtime.session_agent.agent import handle_session_action
from runtime.session_agent.ipc import SessionAgentClient, SessionAgentServer
from runtime.session_agent.session_probe import SessionProbeResult, probe_interactive_session


def test_probe_interactive_session_returns_structured_result():
    res = probe_interactive_session()
    assert isinstance(res, SessionProbeResult)
    assert isinstance(res.interactive_available, bool)
    assert isinstance(res.session_locked, bool)
    assert isinstance(res.reason, str) and len(res.reason) > 0


@pytest.mark.asyncio
async def test_session_agent_ipc_authenticated_roundtrip():
    async def handler(action: str, params: dict) -> dict:
        return {"ok": True, "echo": action, "params": params}

    server = SessionAgentServer(handler, host="127.0.0.1", port=0, master_key="a" * 64)
    await server.start()
    try:
        client = SessionAgentClient(host="127.0.0.1", port=server.port, master_key="a" * 64)
        res = await client.call("ping", {"x": 1})
        assert res == {"ok": True, "echo": "ping", "params": {"x": 1}}

        bad_client = SessionAgentClient(host="127.0.0.1", port=server.port, master_key="b" * 64)
        bad_res = await bad_client.call("ping")
        assert bad_res["ok"] is False
        assert bad_res["error"] == "unauthorized"
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_session_agent_client_reports_unavailable_without_raising():
    client = SessionAgentClient(host="127.0.0.1", port=59999, master_key="a" * 64, timeout=0.5)
    res = await client.call("get_active_window")
    assert res["ok"] is False
    assert res["error"] == "session_agent_unavailable"
    assert res["interactive_available"] is False


@pytest.mark.asyncio
async def test_handle_session_action_refuses_gui_when_locked():
    locked = SessionProbeResult(
        interactive_available=False,
        session_locked=True,
        session_id=1,
        reason="desktop_locked_or_non_interactive",
        platform="Windows",
    )
    with patch("runtime.session_agent.agent.probe_interactive_session", return_value=locked):
        res = await handle_session_action("get_active_window", {})
        assert res["ok"] is False
        assert res["error"] == "desktop_locked_or_unavailable"
        assert res["session_locked"] is True

        # ping and get_session_state still work accurately
        state_res = await handle_session_action("get_session_state", {})
        assert state_res["ok"] is True
        assert state_res["interactive_available"] is False


@pytest.mark.asyncio
async def test_handle_session_action_validates_url_and_app_allowlist():
    unlocked = SessionProbeResult(
        interactive_available=True,
        session_locked=False,
        session_id=1,
        reason="interactive_desktop_unlocked",
        platform="Windows",
    )
    with patch("runtime.session_agent.agent.probe_interactive_session", return_value=unlocked):
        bad_url = await handle_session_action("open_url", {"url": "file:///C:/Windows/System32"})
        assert bad_url["ok"] is False
        assert bad_url["error"] == "invalid_url_scheme"

        bad_app = await handle_session_action("open_application", {"app": "rm_rf_everything"})
        assert bad_app["ok"] is False
        assert bad_app["error"] == "application_not_allowed"


def test_collect_hardware_telemetry_with_mocked_gpu_and_ollama():
    fake_nvsmi = MagicMock(returncode=0, stdout="1024, 6144, 18, 54, NVIDIA GeForce RTX 4050 Laptop GPU\n")
    with (
        patch("shutil.which", return_value="nvidia-smi"),
        patch("subprocess.run", return_value=fake_nvsmi),
        patch("runtime.background.hardware_monitor.check_ollama_health", return_value=(True, ["qwen2.5:7b"], ["qwen2.5:7b"])),
    ):
        snap = collect_hardware_telemetry(include_ollama=True)
        assert snap.gpu_available is True
        assert "RTX 4050" in snap.gpu_name
        assert snap.vram_used_mb == 1024
        assert snap.vram_total_mb == 6144
        assert snap.vram_free_mb == 5120
        assert snap.gpu_temp_c == 54
        assert snap.ollama_available is True
        assert "qwen2.5:7b" in snap.ollama_models


def test_background_supervisor_restarts_crashed_child_and_writes_heartbeat(tmp_path: Path):
    hb = tmp_path / "runtime_heartbeat.json"
    # Child exits immediately with code 1
    cmd = [sys.executable, "-c", "import sys; sys.exit(1)"]
    sup = BackgroundSupervisor(
        command=cmd,
        heartbeat_path=hb,
        min_backoff_s=0.05,
        max_backoff_s=0.1,
        poll_interval_s=0.05,
        auto_start_ollama=False,
    )
    with patch("runtime.background.supervisor.collect_hardware_telemetry") as mock_tel:
        mock_tel.return_value.to_dict.return_value = {"cpu_percent": 5.0}
        rc = sup.run_forever(max_restarts=1)

    assert rc == 1
    assert sup.restart_count == 2
    assert hb.exists()
    data = json.loads(hb.read_text(encoding="utf-8"))
    assert data["state"] == "failed"
    assert data["restart_count"] == 2
