"""Unified Windows Integration Layer facade with timeouts, cancellation, and verification."""
from __future__ import annotations

import asyncio
from typing import Any, Callable, TypeVar

from . import apps_and_processes, audio_and_notifications, explorer_and_startup, ui_automation, windows_and_displays
from .models import WindowsActionResult

T = TypeVar("T")


class WindowsIntegrationLayer:
    """Single unified Windows interaction layer for SAM agents and runtime."""

    def __init__(self, *, default_timeout_s: float = 15.0) -> None:
        self.default_timeout_s = float(default_timeout_s)

    async def _run(
        self,
        action_name: str,
        fn: Callable[..., WindowsActionResult],
        *args: Any,
        timeout_s: float | None = None,
        cancel_token: Any = None,
        **kwargs: Any,
    ) -> WindowsActionResult:
        if cancel_token is not None and getattr(cancel_token, "is_cancelled", lambda: False)():
            return WindowsActionResult(
                success=False,
                action=action_name,
                error="Operation cancelled before execution.",
            )
        t = self.default_timeout_s if timeout_s is None else float(timeout_s)
        try:
            return await asyncio.wait_for(asyncio.to_thread(fn, *args, **kwargs), timeout=t)
        except asyncio.TimeoutError:
            return WindowsActionResult(
                success=False,
                action=action_name,
                error=f"Windows operation '{action_name}' timed out after {t:.1f}s.",
            )
        except Exception as exc:
            return WindowsActionResult(
                success=False,
                action=action_name,
                error=str(exc),
            )

    # ---- Windows & Displays ----
    async def list_displays(self, **kw: Any) -> WindowsActionResult:
        return await self._run("list_displays", windows_and_displays.list_displays, **kw)

    async def list_windows(self) -> list[dict[str, Any]]:
        return await asyncio.wait_for(asyncio.to_thread(windows_and_displays.list_windows), timeout=self.default_timeout_s)

    async def get_active_window(self) -> dict[str, Any] | None:
        return await asyncio.wait_for(asyncio.to_thread(windows_and_displays.get_active_window), timeout=self.default_timeout_s)

    async def focus_window(self, title: str, **kw: Any) -> WindowsActionResult:
        return await self._run("focus_window", windows_and_displays.focus_window, title, **kw)

    async def manage_window(self, title: str, action: str, **kw: Any) -> WindowsActionResult:
        return await self._run("manage_window", windows_and_displays.manage_window, title, action, **kw)

    async def position_window(self, title: str, **kw: Any) -> WindowsActionResult:
        return await self._run("position_window", windows_and_displays.position_window, title, **kw)

    # ---- UI Automation & Accessibility ----
    async def inspect_ui_tree(self, window_title: str | None = None, *, max_depth: int = 3, max_nodes: int = 60) -> WindowsActionResult:
        return await self._run(
            "ui_tree", ui_automation.inspect_ui_tree, window_title, max_depth=max_depth, max_nodes=max_nodes
        )

    async def invoke_ui_element(self, *, name: str = "", automation_id: str = "", control_type: str = "", window_title: str | None = None) -> WindowsActionResult:
        return await self._run(
            "ui_click",
            ui_automation.invoke_ui_element,
            name=name, automation_id=automation_id, control_type=control_type, window_title=window_title,
        )

    async def set_ui_element_value(self, text: str, *, name: str = "", automation_id: str = "", window_title: str | None = None) -> WindowsActionResult:
        return await self._run(
            "ui_type",
            ui_automation.set_ui_element_value,
            text, name=name, automation_id=automation_id, window_title=window_title,
        )

    # ---- Applications & Processes ----
    async def list_installed_apps(self, *, query: str = "", limit: int = 80) -> list[dict[str, Any]]:
        return await asyncio.wait_for(
            asyncio.to_thread(apps_and_processes.list_installed_apps, query=query, limit=limit),
            timeout=self.default_timeout_s,
        )

    async def open_app(self, app_name: str, *, args: list[str] | None = None) -> WindowsActionResult:
        return await self._run("open_app", apps_and_processes.open_app, app_name, args=args)

    async def open_url(self, url: str) -> WindowsActionResult:
        return await self._run("open_url", apps_and_processes.open_url, url)

    async def list_processes(self, *, filter_name: str = "", limit: int = 40) -> list[dict[str, Any]]:
        return await asyncio.wait_for(
            asyncio.to_thread(apps_and_processes.list_processes, filter_name=filter_name, limit=limit),
            timeout=self.default_timeout_s,
        )

    async def terminate_process(self, pid: int) -> WindowsActionResult:
        return await self._run("terminate_process", apps_and_processes.terminate_process, pid)

    # ---- Audio & Notifications ----
    async def list_audio_devices(self) -> WindowsActionResult:
        return await self._run("list_audio_devices", audio_and_notifications.list_audio_devices)

    async def set_master_volume(self, *, volume_pct: int | None = None, mute: bool | None = None) -> WindowsActionResult:
        return await self._run("set_volume", audio_and_notifications.set_master_volume, volume_pct=volume_pct, mute=mute)

    async def send_notification(self, title: str, message: str, *, app_id: str = "SAM Companion") -> WindowsActionResult:
        return await self._run("send_notification", audio_and_notifications.send_windows_notification, title, message, app_id=app_id)

    # ---- Explorer, Files, Clipboard, Startup ----
    async def reveal_in_explorer(self, path: str) -> WindowsActionResult:
        return await self._run("reveal_in_explorer", explorer_and_startup.reveal_in_explorer, path)

    async def search_files(self, query: str, *, root: str = "", max_results: int = 30) -> WindowsActionResult:
        return await self._run("search_files", explorer_and_startup.search_files, query, root=root, max_results=max_results)

    async def read_clipboard(self) -> WindowsActionResult:
        return await self._run("read_clipboard", explorer_and_startup.read_clipboard)

    async def write_clipboard(self, text: str) -> WindowsActionResult:
        return await self._run("write_clipboard", explorer_and_startup.write_clipboard, text)

    async def get_startup_status(self) -> WindowsActionResult:
        return await self._run("startup_status", explorer_and_startup.get_startup_status)

    async def set_startup_enabled(self, enabled: bool, *, command: str | None = None) -> WindowsActionResult:
        return await self._run("set_startup", explorer_and_startup.set_startup_enabled, enabled, command=command)

    def status(self) -> dict[str, Any]:
        return {
            "available": True,
            "default_timeout_s": self.default_timeout_s,
            "capabilities": [
                "windows", "displays", "uia_accessibility", "apps", "processes",
                "core_audio", "toast_notifications", "explorer", "file_search",
                "clipboard", "hkcu_startup",
            ],
        }


_DEFAULT_LAYER: WindowsIntegrationLayer | None = None


def get_windows_layer() -> WindowsIntegrationLayer:
    global _DEFAULT_LAYER
    if _DEFAULT_LAYER is None:
        _DEFAULT_LAYER = WindowsIntegrationLayer()
    return _DEFAULT_LAYER
