"""Win32 window management and multi-monitor display awareness."""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import time
from typing import Any

from .models import WindowsActionResult, audit_windows_action

try:
    import win32api
    import win32con
    import win32gui
    import win32process
    _HAS_WIN32 = True
except ImportError:
    _HAS_WIN32 = False


def list_displays() -> WindowsActionResult:
    """Enumerate all connected monitors with bounds, work area, primary flag, and DPI."""
    t0 = time.monotonic()
    displays: list[dict[str, Any]] = []
    if _HAS_WIN32:
        try:
            monitors = win32api.EnumDisplayMonitors(None, None)
            for idx, (hmon, _hdc, rect) in enumerate(monitors):
                info = win32api.GetMonitorInfo(hmon)
                work = info.get("Work", rect)
                flags = int(info.get("Flags", 0))
                dpi_x, dpi_y = 96, 96
                try:
                    dx = ctypes.c_uint()
                    dy = ctypes.c_uint()
                    if ctypes.windll.shcore.GetDpiForMonitor(int(hmon), 0, ctypes.byref(dx), ctypes.byref(dy)) == 0:
                        dpi_x, dpi_y = int(dx.value), int(dy.value)
                except Exception:
                    pass
                displays.append({
                    "index": idx,
                    "device": str(info.get("Device", f"DISPLAY{idx + 1}")),
                    "primary": bool(flags & 1),
                    "bounds": {"left": rect[0], "top": rect[1], "right": rect[2], "bottom": rect[3],
                               "width": rect[2] - rect[0], "height": rect[3] - rect[1]},
                    "work_area": {"left": work[0], "top": work[1], "right": work[2], "bottom": work[3],
                                  "width": work[2] - work[0], "height": work[3] - work[1]},
                    "dpi": dpi_x,
                    "scale_pct": round((dpi_x / 96.0) * 100),
                })
            return WindowsActionResult(
                success=True, action="list_displays", verified=True,
                data={"displays": displays, "count": len(displays)},
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
        except Exception as exc:
            return WindowsActionResult(
                success=False, action="list_displays", error=str(exc),
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
    # Fallback via user32 GetSystemMetrics
    try:
        user32 = ctypes.windll.user32
        w = int(user32.GetSystemMetrics(0))
        h = int(user32.GetSystemMetrics(1))
        displays.append({
            "index": 0, "device": "PRIMARY", "primary": True,
            "bounds": {"left": 0, "top": 0, "right": w, "bottom": h, "width": w, "height": h},
            "work_area": {"left": 0, "top": 0, "right": w, "bottom": h, "width": w, "height": h},
            "dpi": 96, "scale_pct": 100,
        })
        return WindowsActionResult(
            success=True, action="list_displays", verified=True,
            data={"displays": displays, "count": 1},
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except Exception as exc:
        return WindowsActionResult(
            success=False, action="list_displays", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )


def list_windows() -> list[dict[str, Any]]:
    """Enumerate visible top-level windows using sam_native or Win32 fallback."""
    try:
        from runtime import native_bridge
        if native_bridge.is_available():
            wins = native_bridge.list_windows()
            if isinstance(wins, list):
                return wins
    except Exception:
        pass
    if not _HAS_WIN32:
        return []
    rows: list[dict[str, Any]] = []

    def _cb(hwnd: int, _lparam: Any) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd) or ""
        if not title.strip():
            return True
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
        except Exception:
            pid = 0
        try:
            rect = win32gui.GetWindowRect(hwnd)
            bounds = {"left": rect[0], "top": rect[1], "right": rect[2], "bottom": rect[3]}
        except Exception:
            bounds = {}
        rows.append({
            "hwnd": int(hwnd),
            "title": title,
            "class_name": win32gui.GetClassName(hwnd) or "",
            "pid": int(pid),
            "bounds": bounds,
        })
        return True

    win32gui.EnumWindows(_cb, None)
    return rows


def get_active_window() -> dict[str, Any] | None:
    """Return the current foreground window metadata."""
    try:
        from runtime import native_bridge
        if native_bridge.is_available():
            win = native_bridge.get_active_window()
            if win is not None:
                return win
    except Exception:
        pass
    if not _HAS_WIN32:
        return None
    hwnd = win32gui.GetForegroundWindow()
    if not hwnd:
        return None
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
    except Exception:
        pid = 0
    return {
        "hwnd": int(hwnd),
        "title": win32gui.GetWindowText(hwnd) or "",
        "class_name": win32gui.GetClassName(hwnd) or "",
        "pid": int(pid),
    }


def _find_window_hwnd(title: str) -> tuple[int | None, str]:
    needle = (title or "").strip().lower()
    if not needle or not _HAS_WIN32:
        return None, ""
    exact: tuple[int, str] | None = None
    partial: tuple[int, str] | None = None

    def _cb(hwnd: int, _lp: Any) -> bool:
        nonlocal exact, partial
        if not win32gui.IsWindowVisible(hwnd):
            return True
        wtitle = win32gui.GetWindowText(hwnd) or ""
        if not wtitle:
            return True
        low = wtitle.lower()
        if low == needle and exact is None:
            exact = (hwnd, wtitle)
            return False
        if needle in low and partial is None:
            partial = (hwnd, wtitle)
        return True

    try:
        win32gui.EnumWindows(_cb, None)
    except Exception:
        pass
    chosen = exact or partial
    return chosen if chosen else (None, "")


def focus_window(title: str) -> WindowsActionResult:
    """Bring a window matching `title` to the foreground and verify activation."""
    t0 = time.monotonic()
    hwnd, matched_title = _find_window_hwnd(title)
    if not hwnd or not _HAS_WIN32:
        res = WindowsActionResult(
            success=False, action="focus_window", verified=False,
            error=f"No visible window matching '{title}' found.",
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
        audit_windows_action("focus_window", params={"title": title}, success=False, error=res.error)
        return res
    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            # AttachThreadInput fallback when foreground lock is active
            fg = win32gui.GetForegroundWindow()
            fg_tid = win32process.GetWindowThreadProcessId(fg)[0] if fg else 0
            cur_tid = win32api.GetCurrentThreadId()
            if fg_tid and fg_tid != cur_tid:
                ctypes.windll.user32.AttachThreadInput(cur_tid, fg_tid, True)
                try:
                    win32gui.SetForegroundWindow(hwnd)
                finally:
                    ctypes.windll.user32.AttachThreadInput(cur_tid, fg_tid, False)
        time.sleep(0.05)
        fg_now = win32gui.GetForegroundWindow()
        verified = int(fg_now) == int(hwnd)
        res = WindowsActionResult(
            success=True, action="focus_window", verified=verified,
            data={"hwnd": int(hwnd), "title": matched_title},
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
        audit_windows_action("focus_window", params={"title": title}, success=True, verified=verified)
        return res
    except Exception as exc:
        res = WindowsActionResult(
            success=False, action="focus_window", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
        audit_windows_action("focus_window", params={"title": title}, success=False, error=str(exc))
        return res


def manage_window(title: str, action: str) -> WindowsActionResult:
    """Minimize, maximize, restore, or close a window matching `title`."""
    t0 = time.monotonic()
    act = (action or "").strip().lower()
    hwnd, matched_title = _find_window_hwnd(title)
    if not hwnd or not _HAS_WIN32:
        res = WindowsActionResult(
            success=False, action=f"manage_window:{act}",
            error=f"No visible window matching '{title}' found.",
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
        audit_windows_action(f"manage_window:{act}", params={"title": title}, success=False, error=res.error)
        return res
    try:
        if act == "minimize":
            win32gui.ShowWindow(hwnd, win32con.SW_MINIMIZE)
            verified = bool(win32gui.IsIconic(hwnd))
        elif act == "maximize":
            win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
            verified = True
        elif act == "restore":
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            verified = not bool(win32gui.IsIconic(hwnd))
        elif act == "close":
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
            time.sleep(0.1)
            verified = not bool(win32gui.IsWindow(hwnd) and win32gui.IsWindowVisible(hwnd))
        else:
            return WindowsActionResult(
                success=False, action=f"manage_window:{act}",
                error=f"Unsupported window action '{action}'. Use minimize, maximize, restore, or close.",
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
        res = WindowsActionResult(
            success=True, action=f"manage_window:{act}", verified=verified,
            data={"hwnd": int(hwnd), "title": matched_title, "state": act},
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
        audit_windows_action(f"manage_window:{act}", params={"title": title}, success=True, verified=verified)
        return res
    except Exception as exc:
        res = WindowsActionResult(
            success=False, action=f"manage_window:{act}", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
        audit_windows_action(f"manage_window:{act}", params={"title": title}, success=False, error=str(exc))
        return res


def position_window(
    title: str,
    *,
    x: int | None = None,
    y: int | None = None,
    width: int | None = None,
    height: int | None = None,
    monitor_index: int | None = None,
    snap: str | None = None,
) -> WindowsActionResult:
    """Move, resize, or snap a window onto a specific monitor work area."""
    t0 = time.monotonic()
    hwnd, matched_title = _find_window_hwnd(title)
    if not hwnd or not _HAS_WIN32:
        return WindowsActionResult(
            success=False, action="position_window",
            error=f"No visible window matching '{title}' found.",
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        cur_rect = win32gui.GetWindowRect(hwnd)
        cur_w = cur_rect[2] - cur_rect[0]
        cur_h = cur_rect[3] - cur_rect[1]

        displays_res = list_displays()
        displays = (displays_res.data or {}).get("displays", []) if displays_res.success else []
        mon = None
        if monitor_index is not None and 0 <= monitor_index < len(displays):
            mon = displays[monitor_index]
        elif displays:
            mon = next((d for d in displays if d.get("primary")), displays[0])

        if snap and mon:
            wa = mon["work_area"]
            s = snap.strip().lower()
            if s == "left":
                tx, ty, tw, th = wa["left"], wa["top"], wa["width"] // 2, wa["height"]
            elif s == "right":
                tx, ty, tw, th = wa["left"] + wa["width"] // 2, wa["top"], wa["width"] // 2, wa["height"]
            elif s == "top":
                tx, ty, tw, th = wa["left"], wa["top"], wa["width"], wa["height"] // 2
            elif s == "bottom":
                tx, ty, tw, th = wa["left"], wa["top"] + wa["height"] // 2, wa["width"], wa["height"] // 2
            elif s == "maximize":
                win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
                audit_windows_action("position_window", params={"title": title, "snap": "maximize"}, success=True, verified=True)
                return WindowsActionResult(
                    success=True, action="position_window", verified=True,
                    data={"hwnd": int(hwnd), "title": matched_title, "snap": "maximize"},
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                )
            else:
                tx, ty, tw, th = wa["left"], wa["top"], wa["width"], wa["height"]
        else:
            base_x = mon["work_area"]["left"] if mon and x is None else (x if x is not None else cur_rect[0])
            base_y = mon["work_area"]["top"] if mon and y is None else (y if y is not None else cur_rect[1])
            tx = int(base_x)
            ty = int(base_y)
            tw = int(width if width is not None else cur_w)
            th = int(height if height is not None else cur_h)

        win32gui.MoveWindow(hwnd, tx, ty, tw, th, True)
        new_rect = win32gui.GetWindowRect(hwnd)
        verified = abs(new_rect[0] - tx) <= 20 and abs(new_rect[1] - ty) <= 20
        audit_windows_action(
            "position_window",
            params={"title": title, "x": tx, "y": ty, "width": tw, "height": th, "snap": snap},
            success=True, verified=verified,
        )
        return WindowsActionResult(
            success=True, action="position_window", verified=verified,
            data={"hwnd": int(hwnd), "title": matched_title,
                  "bounds": {"left": new_rect[0], "top": new_rect[1], "right": new_rect[2], "bottom": new_rect[3]}},
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except Exception as exc:
        audit_windows_action("position_window", params={"title": title}, success=False, error=str(exc))
        return WindowsActionResult(
            success=False, action="position_window", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
