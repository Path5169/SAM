"""Local Chromium profile discovery and optional Chrome DevTools Protocol bridge.

The bridge is deliberately truthful: profile files can be inventoried locally, but
open tabs are only controllable when the user has explicitly started Chromium with
an available loopback DevTools endpoint (or a future SAM extension provides one).
No passwords, cookies, history databases, or profile secrets are read here.
"""
from __future__ import annotations

import asyncio
import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlopen, Request


@dataclass(frozen=True)
class BrowserTarget:
    target_id: str
    title: str
    url: str
    websocket_url: str
    target_type: str = "page"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "title": self.title,
            "url": self.url,
            "websocket_url": self.websocket_url,
            "target_type": self.target_type,
        }


def _cdp_base_url() -> str:
    raw = os.environ.get("SAM_CHROME_CDP_URL", "http://127.0.0.1:9222").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("SAM_CHROME_CDP_URL must be an HTTP(S) loopback DevTools endpoint")
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Chrome DevTools endpoint must be loopback-only")
    return raw.rstrip("/")


def _get_json(path: str, *, timeout: float = 2.0) -> Any:
    url = f"{_cdp_base_url()}{path}"
    req = Request(url, headers={"Accept": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def _profile_roots() -> dict[str, Path]:
    home = Path.home()
    if platform.system() == "Windows":
        local = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
        return {
            "chrome": local / "Google" / "Chrome" / "User Data",
            "edge": local / "Microsoft" / "Edge" / "User Data",
            "brave": local / "BraveSoftware" / "Brave-Browser" / "User Data",
        }
    if platform.system() == "Darwin":
        support = home / "Library" / "Application Support"
        return {
            "chrome": support / "Google" / "Chrome",
            "edge": support / "Microsoft Edge",
            "brave": support / "BraveSoftware" / "Brave-Browser",
        }
    config = home / ".config"
    return {
        "chrome": config / "google-chrome",
        "edge": config / "microsoft-edge",
        "brave": config / "BraveSoftware" / "Brave-Browser",
    }


def discover_profiles(browser: str = "all") -> list[dict[str, Any]]:
    """Return profile names and paths only; never reads cookies or credentials."""
    selected = (browser or "all").strip().lower()
    rows: list[dict[str, Any]] = []
    for name, root in _profile_roots().items():
        if selected not in {"all", ""} and selected != name:
            continue
        if not root.is_dir():
            continue
        local_state: dict[str, Any] = {}
        state_path = root / "Local State"
        try:
            if state_path.is_file():
                raw = json.loads(state_path.read_text(encoding="utf-8", errors="replace"))
                local_state = raw if isinstance(raw, dict) else {}
        except Exception:
            local_state = {}
        cache = ((local_state.get("profile") or {}).get("info_cache") or {})
        for profile_dir in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if not profile_dir.is_dir() or not (profile_dir.name == "Default" or profile_dir.name.startswith("Profile ")):
                continue
            info = cache.get(profile_dir.name) if isinstance(cache, dict) else {}
            info = info if isinstance(info, dict) else {}
            rows.append({
                "browser": name,
                "profile": profile_dir.name,
                "display_name": str(info.get("name") or profile_dir.name),
                "path": str(profile_dir),
                "exists": True,
                "connected": False,
            })
    return rows


def _targets_sync() -> list[BrowserTarget]:
    raw = _get_json("/json/list")
    if not isinstance(raw, list):
        return []
    targets: list[BrowserTarget] = []
    for item in raw:
        if not isinstance(item, dict) or item.get("type") != "page":
            continue
        ws = str(item.get("webSocketDebuggerUrl") or "")
        tid = str(item.get("id") or "")
        if not tid or not ws:
            continue
        targets.append(BrowserTarget(tid, str(item.get("title") or ""), str(item.get("url") or ""), ws))
    return targets


async def _cdp_command(target: BrowserTarget, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Send one CDP command through the already-discovered target WebSocket."""
    try:
        import websockets
    except ImportError as exc:
        raise RuntimeError("Python websockets package is required for Chrome control") from exc
    request_id = int(time.time() * 1000000) % 2000000000
    async with websockets.connect(target.websocket_url, open_timeout=3, close_timeout=2, max_size=8 * 1024 * 1024) as socket:
        await socket.send(json.dumps({"id": request_id, "method": method, "params": params or {}}))
        while True:
            message = json.loads(await asyncio.wait_for(socket.recv(), timeout=8))
            if message.get("id") != request_id:
                continue
            if "error" in message:
                raise RuntimeError(str(message["error"]))
            return message.get("result") or {}


async def status(browser: str = "all") -> dict[str, Any]:
    profiles = await asyncio.to_thread(discover_profiles, browser)
    try:
        targets = await asyncio.to_thread(_targets_sync)
    except Exception as exc:
        return {
            "available": False,
            "bridge": "chrome_devtools_protocol",
            "endpoint": _cdp_base_url(),
            "profiles": profiles,
            "tabs": [],
            "error": "browser_bridge_unavailable",
            "detail": str(exc),
        }
    return {
        "available": True,
        "bridge": "chrome_devtools_protocol",
        "endpoint": _cdp_base_url(),
        "profiles": profiles,
        "tabs": [target.to_dict() for target in targets],
    }


async def tabs() -> dict[str, Any]:
    try:
        targets = await asyncio.to_thread(_targets_sync)
    except Exception as exc:
        return {"available": False, "tabs": [], "error": "browser_bridge_unavailable", "detail": str(exc)}
    return {"available": True, "tabs": [target.to_dict() for target in targets]}


async def _find_target(target_id: str) -> BrowserTarget:
    targets = await asyncio.to_thread(_targets_sync)
    if target_id:
        for target in targets:
            if target.target_id == target_id:
                return target
        raise ValueError(f"Unknown browser target: {target_id}")
    if not targets:
        raise RuntimeError("No controllable browser tabs are connected")
    return targets[0]


async def read_page(target_id: str = "", max_chars: int = 30000) -> dict[str, Any]:
    target = await _find_target(target_id)
    result = await _cdp_command(target, "Runtime.evaluate", {
        "expression": "document.body ? document.body.innerText : ''",
        "returnByValue": True,
        "awaitPromise": True,
    })
    value = ((result.get("result") or {}).get("value") or "")
    text = str(value)[: max(1000, min(int(max_chars), 100000))]
    return {"available": True, "target": target.to_dict(), "text": text, "verified": True}


async def navigate(url: str, target_id: str = "") -> dict[str, Any]:
    parsed = urlparse(str(url).strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Only valid HTTP(S) URLs can be opened in a connected browser tab")
    target = await _find_target(target_id)
    await _cdp_command(target, "Page.navigate", {"url": url})
    await asyncio.sleep(0.5)
    refreshed = await asyncio.to_thread(_targets_sync)
    observed = next((item for item in refreshed if item.target_id == target.target_id), None)
    verified = bool(observed and (observed.url == url or observed.url.startswith(url)))
    return {
        "available": True,
        "target": observed.to_dict() if observed else target.to_dict(),
        "requested_url": url,
        "verified": verified,
        "error": None if verified else "navigation_not_verified",
    }
