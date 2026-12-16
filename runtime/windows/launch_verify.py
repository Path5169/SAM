"""Evidence-based verification that a launched Windows application really started.

Launching is not success: ``subprocess.Popen`` or ``os.startfile`` can return while nothing appears
(bad shortcut, blocked app, crashed on start). We only claim a launch when we can see either a new
matching process or a new visible, titled top-level window.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any


def visible_window_handles() -> dict[int, str]:
    """Return {hwnd: title} for visible, titled top-level windows. Empty if win32gui is unavailable."""
    try:
        import win32gui  # type: ignore
    except Exception:
        return {}
    found: dict[int, str] = {}

    def _cb(hwnd: int, _extra: Any) -> None:
        try:
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd) or ""
                if title.strip():
                    found[int(hwnd)] = title
        except Exception:
            pass

    try:
        win32gui.EnumWindows(_cb, None)
    except Exception:
        pass
    return found


def _target_stem(target: str) -> str:
    t = (target or "").strip().strip('"')
    if not t or t.endswith(":"):
        return ""
    return Path(t).stem.lower()


def verify_app_launch(
    target: str,
    *,
    started_at: float,
    before_windows: dict[int, str] | None = None,
    timeout: float = 8.0,
    interval: float = 0.25,
) -> dict[str, Any]:
    """Poll for evidence that ``target`` started after ``started_at`` (a ``time.time()`` value)."""
    import psutil

    stem = _target_stem(target)
    before = before_windows or {}
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        if stem:
            for proc in psutil.process_iter(["pid", "name", "create_time"]):
                try:
                    info = proc.info
                    name = str(info.get("name") or "")
                    if Path(name).stem.lower() == stem and float(info.get("create_time") or 0) >= started_at - 1.0:
                        return {"verified": True, "evidence": "new_process", "pid": int(info["pid"]), "process": name}
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        now = visible_window_handles()
        new = {h: t for h, t in now.items() if h not in before}
        if new:
            return {"verified": True, "evidence": "new_window", "titles": sorted(new.values())[:5]}
        if time.monotonic() >= deadline:
            return {"verified": False, "evidence": "none",
                    "detail": f"no new '{stem or target}' process or visible window within {timeout:g}s"}
        time.sleep(interval)
