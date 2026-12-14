"""tests/harness/test_system_introspection_and_routing.py

Tests for 100% local OS & browser introspection tools and ChatRuntime routing.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from agent_system.registry import ToolRegistry
from agent_system.system_tools import (
    _scan_chromium_extensions,
    register_system_tools,
)
from runtime.chat.runtime import ChatRuntime
from runtime.events.router import EventRouter
from runtime.session.manager import SessionManager


@pytest.mark.asyncio
async def test_register_system_tools_and_live_health_processes(tmp_path):
    registry = ToolRegistry()
    names = register_system_tools(registry)
    assert set(names) == {
        "system.chrome_extensions",
        "system.health",
        "system.processes",
        "system.installed_apps",
        "system.network_info",
        "system.search_files",
    }

    health = await registry.invoke("system.health")
    assert "os" in health
    assert "disk_free_gb" in health

    procs = await registry.invoke("system.processes", limit=5)
    assert isinstance(procs, list)
    assert len(procs) >= 1

    # Local file search
    sample = tmp_path / "jarvis_notes.txt"
    sample.write_text("local autonomous harness check", encoding="utf-8")
    hits = await registry.invoke("system.search_files", query="autonomous", root=str(tmp_path), content_search=True)
    assert any("jarvis_notes.txt" in h["path"] for h in hits)


def test_scan_chromium_extensions_parses_enabled_disabled_broken_and_i18n(tmp_path, monkeypatch):
    local_app = tmp_path / "AppData" / "Local"
    chrome_default = local_app / "Google" / "Chrome" / "User Data" / "Default"
    ext_root = chrome_default / "Extensions"

    # 1. Enabled extension with __MSG_appName__ i18n
    ext1 = ext_root / "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" / "1.2.3_0"
    (ext1 / "_locales" / "en").mkdir(parents=True)
    (ext1 / "_locales" / "en" / "messages.json").write_text(
        json.dumps({"appName": {"message": "uBlock Origin"}}), encoding="utf-8"
    )
    (ext1 / "manifest.json").write_text(
        json.dumps({"name": "__MSG_appName__", "version": "1.2.3", "manifest_version": 3, "permissions": ["storage"]}),
        encoding="utf-8",
    )

    # 2. Disabled extension
    ext2 = ext_root / "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" / "2.0.0_0"
    ext2.mkdir(parents=True)
    (ext2 / "manifest.json").write_text(
        json.dumps({"name": "Dark Reader", "version": "2.0.0", "manifest_version": 3}),
        encoding="utf-8",
    )

    # 3. Broken extension (missing manifest)
    ext3 = ext_root / "cccccccccccccccccccccccccccccccc" / "0.1_0"
    ext3.mkdir(parents=True)

    (chrome_default / "Preferences").write_text(
        json.dumps({
            "extensions": {
                "settings": {
                    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": {"state": 1},
                    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb": {"state": 0},
                }
            }
        }),
        encoding="utf-8",
    )

    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    monkeypatch.setattr("platform.system", lambda: "Windows")

    report = _scan_chromium_extensions("chrome")
    assert report["total_extensions"] == 3
    assert report["enabled"] == 1
    assert report["disabled"] == 1
    assert report["broken"] == 1
    by_id = {e["id"]: e for e in report["extensions"]}
    assert by_id["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]["name"] == "uBlock Origin"
    assert by_id["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]["working"] is True
    assert by_id["bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"]["status"] == "disabled"
    assert by_id["bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"]["working"] is False
    assert by_id["cccccccccccccccccccccccccccccccc"]["working"] is False


@pytest.mark.asyncio
async def test_chat_runtime_routes_chrome_extensions_without_fake_permission_loop(tmp_path, monkeypatch):
    local_app = tmp_path / "AppData" / "Local"
    ext_dir = local_app / "Google" / "Chrome" / "User Data" / "Default" / "Extensions" / "dddddddddddddddddddddddddddddddd" / "1.0_0"
    ext_dir.mkdir(parents=True)
    (ext_dir / "manifest.json").write_text(
        json.dumps({"name": "React Developer Tools", "version": "1.0", "manifest_version": 3}),
        encoding="utf-8",
    )
    (local_app / "Google" / "Chrome" / "User Data" / "Default" / "Preferences").write_text(
        json.dumps({"extensions": {"settings": {"dddddddddddddddddddddddddddddddd": {"state": 1}}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    monkeypatch.setattr("platform.system", lambda: "Windows")

    registry = ToolRegistry()
    register_system_tools(registry)
    app = SimpleNamespace(agent_system_components={"registry": registry}, adapters={})
    sessions = SessionManager()
    session = sessions.create()
    chat = ChatRuntime(app, sessions, EventRouter())

    out = await chat.handle_text(
        session.id,
        "can you check all the chrome extensions ? which i haev insalled in this device and are working",
    )
    assert "React Developer Tools" in out.text
    assert "enabled" in out.text.lower()
    assert "would you like to proceed" not in out.text.lower()
