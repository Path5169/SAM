"""Interactive User Session Agent.

Runs inside the logged-in Windows user's desktop session (outside Session 0).
Handles desktop observation, window focus, URL opening, and permitted app
launching, strictly gated by probe_interactive_session().

Usage:
    python -m runtime.session_agent.agent
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SAM_ROOT = Path(__file__).resolve().parent.parent.parent
if str(SAM_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM_ROOT))

from runtime.awareness.service import active_window_handle, active_window_title, focus_window
from .ipc import DEFAULT_IPC_HOST, DEFAULT_IPC_PORT, SessionAgentServer
from .session_probe import probe_interactive_session

logger = logging.getLogger("sam.session_agent")

# Safe allowlist of desktop application aliases for remote launch.
ALLOWED_APPS: dict[str, list[str]] = {
    "vscode": ["code"],
    "code": ["code"],
    "notepad": ["notepad.exe"],
    "explorer": ["explorer.exe"],
    "terminal": ["wt.exe"],
    "powershell": ["powershell.exe"],
    "browser": ["cmd", "/c", "start", ""],
    "chrome": ["cmd", "/c", "start", "chrome"],
    "edge": ["cmd", "/c", "start", "msedge"],
}


async def handle_session_action(action: str, params: dict[str, Any]) -> dict[str, Any]:
    """Dispatch an interactive desktop action after verifying the session is unlocked."""
    probe = probe_interactive_session()

    if action == "ping":
        return {"ok": True, "pong": True, "session": probe.to_dict()}

    if action == "get_session_state":
        return {"ok": True, **probe.to_dict()}

    if not probe.interactive_available:
        return {
            "ok": False,
            "error": "desktop_locked_or_unavailable",
            "reason": probe.reason,
            "interactive_available": False,
            "session_locked": probe.session_locked,
        }

    if action == "get_active_window":
        return {
            "ok": True,
            "title": active_window_title(),
            "handle": active_window_handle(),
            "interactive_available": True,
        }

    if action == "focus_window":
        handle = params.get("handle")
        if not isinstance(handle, int) or handle <= 0:
            return {"ok": False, "error": "invalid_window_handle"}
        focused = focus_window(handle)
        return {"ok": focused, "handle": handle, "error": None if focused else "focus_failed"}

    if action == "open_url":
        url = str(params.get("url", "")).strip()
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return {"ok": False, "error": "invalid_url_scheme"}
        opened = await asyncio.to_thread(webbrowser.open, url)
        return {"ok": bool(opened), "url": url, "error": None if opened else "browser_open_failed"}

    if action == "open_application":
        app_key = str(params.get("app", "")).strip().lower()
        cmd = ALLOWED_APPS.get(app_key)
        if cmd is None:
            return {
                "ok": False,
                "error": "application_not_allowed",
                "allowed_apps": sorted(ALLOWED_APPS.keys()),
            }
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
            )
            return {"ok": True, "app": app_key, "pid": proc.pid}
        except Exception as exc:
            return {"ok": False, "error": "launch_failed", "detail": str(exc)}

    return {"ok": False, "error": f"unknown_action:{action}"}


async def run_agent(host: str = DEFAULT_IPC_HOST, port: int = DEFAULT_IPC_PORT) -> None:
    server = SessionAgentServer(handle_session_action, host=host, port=port)
    await server.start()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    logger.info("SAM Interactive Session Agent running on %s:%d", host, server.port)
    try:
        await stop_event.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await server.stop()
        logger.info("SAM Interactive Session Agent stopped")


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("SAM_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        asyncio.run(run_agent())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
