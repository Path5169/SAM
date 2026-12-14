"""Tests for SAM's unified Windows integration layer and Windows tool bindings."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_system.desktop_tools import register_desktop_tools
from agent_system.registry import ToolRegistry
from agent_system.system_tools import register_system_tools
from runtime.windows import WindowsIntegrationLayer, get_windows_layer


@pytest.mark.asyncio
async def test_windows_layer_displays_and_windows():
    layer = get_windows_layer()
    disp = await layer.list_displays()
    assert disp.success is True
    assert disp.verified is True
    assert disp.data["count"] >= 1
    assert disp.data["displays"][0]["bounds"]["width"] > 0

    wins = await layer.list_windows()
    assert isinstance(wins, list)


@pytest.mark.asyncio
async def test_windows_layer_audio_devices_and_processes():
    layer = get_windows_layer()
    audio = await layer.list_audio_devices()
    assert audio.success is True
    assert "devices" in audio.data

    procs = await layer.list_processes(limit=10)
    assert isinstance(procs, list)
    assert len(procs) >= 1


@pytest.mark.asyncio
async def test_windows_layer_refuses_protected_pids():
    layer = get_windows_layer()
    for protected_pid in (0, 4, os.getpid()):
        res = await layer.terminate_process(protected_pid)
        assert res.success is False
        assert "protected" in res.error.lower() or "refusing" in res.error.lower()


@pytest.mark.asyncio
async def test_windows_layer_cancellation_token_and_timeout():
    layer = WindowsIntegrationLayer(default_timeout_s=0.05)

    class _Cancelled:
        def is_cancelled(self) -> bool:
            return True

    res = await layer._run("noop", lambda: None, cancel_token=_Cancelled())  # type: ignore[arg-type]
    assert res.success is False
    assert "cancelled" in res.error.lower()


@pytest.mark.asyncio
async def test_windows_layer_search_files(tmp_path: Path):
    target = tmp_path / "sam_test_doc.txt"
    target.write_text("hello sam", encoding="utf-8")
    layer = get_windows_layer()
    res = await layer.search_files("sam_test_doc", root=str(tmp_path))
    assert res.success is True
    assert res.data["count"] >= 1
    assert any("sam_test_doc.txt" in m["path"] for m in res.data["matches"])


@pytest.mark.asyncio
async def test_windows_layer_startup_status_read_only():
    layer = get_windows_layer()
    res = await layer.get_startup_status()
    assert res.success is True
    assert res.data["hive"] == "HKCU"
    assert isinstance(res.data["enabled"], bool)


@pytest.mark.asyncio
async def test_desktop_and_system_tools_register_unified_windows_tools():
    reg = ToolRegistry()
    sys_names = register_system_tools(reg)
    desk_count = register_desktop_tools(reg)
    assert desk_count == 22
    assert len(sys_names) == 14
    for expected in (
        "desktop.position_window",
        "desktop.reveal_in_explorer",
        "desktop.notify_windows",
        "system.displays",
        "system.audio_devices",
        "system.set_volume",
        "system.startup_status",
        "system.set_startup",
    ):
        assert reg.get(expected) is not None
    # Invoke read-only system.displays through ToolRegistry
    out = await reg.invoke("system.displays")
    assert out.success is True
    assert out.data["count"] >= 1
