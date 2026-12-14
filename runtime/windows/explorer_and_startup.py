"""File Explorer, file search, clipboard, and HKCU Windows startup integration."""
from __future__ import annotations

import os
import subprocess
import sys
import time
import winreg
from pathlib import Path
from typing import Any

from .models import WindowsActionResult, audit_windows_action

_RUN_SUBKEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_STARTUP_VALUE_NAME = "SAMCompanion"


def reveal_in_explorer(path: str) -> WindowsActionResult:
    """Open Windows File Explorer and select `path` (or open directory if folder)."""
    t0 = time.monotonic()
    p = Path(path).expanduser()
    if not p.exists():
        return WindowsActionResult(
            success=False, action="reveal_in_explorer",
            error=f"Path does not exist: {p}",
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    try:
        resolved = str(p.resolve())
        if p.is_file():
            subprocess.Popen(
                ["explorer.exe", f"/select,{resolved}"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        else:
            subprocess.Popen(
                ["explorer.exe", resolved],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        audit_windows_action("reveal_in_explorer", params={"path": resolved}, success=True, verified=True)
        return WindowsActionResult(
            success=True, action="reveal_in_explorer", verified=True,
            data={"path": resolved},
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except Exception as exc:
        audit_windows_action("reveal_in_explorer", params={"path": path}, success=False, error=str(exc))
        return WindowsActionResult(
            success=False, action="reveal_in_explorer", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )


def search_files(
    query: str,
    *,
    root: str = "",
    max_results: int = 30,
) -> WindowsActionResult:
    """Search files under `root` (defaults to user home) using sam_native or os.walk."""
    t0 = time.monotonic()
    q = (query or "").strip()
    if not q:
        return WindowsActionResult(success=False, action="search_files", error="query is required")
    base = Path(root).expanduser() if root else Path.home()
    if not base.exists():
        return WindowsActionResult(success=False, action="search_files", error=f"Search root does not exist: {base}")

    try:
        from runtime import native_bridge
        if native_bridge.is_available():
            matches = native_bridge.search_files(str(base), q, max_results=max_results)
            if isinstance(matches, list):
                return WindowsActionResult(
                    success=True, action="search_files", verified=True,
                    data={"root": str(base), "matches": matches, "count": len(matches), "backend": "sam_native"},
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                )
    except Exception:
        pass

    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", "target", "experiments", "AppData"}
    q_low = q.lower()
    matches_py: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith(".")]
        for fname in filenames:
            if q_low in fname.lower():
                full = Path(dirpath) / fname
                try:
                    st = full.stat()
                    matches_py.append({
                        "path": str(full),
                        "name": fname,
                        "size": st.st_size,
                    })
                except OSError:
                    matches_py.append({"path": str(full), "name": fname})
                if len(matches_py) >= max_results:
                    return WindowsActionResult(
                        success=True, action="search_files", verified=True,
                        data={"root": str(base), "matches": matches_py, "count": len(matches_py), "backend": "python"},
                        duration_ms=(time.monotonic() - t0) * 1000.0,
                    )
    return WindowsActionResult(
        success=True, action="search_files", verified=True,
        data={"root": str(base), "matches": matches_py, "count": len(matches_py), "backend": "python"},
        duration_ms=(time.monotonic() - t0) * 1000.0,
    )


def read_clipboard() -> WindowsActionResult:
    """Read current Windows clipboard text via sam_native or pyperclip."""
    t0 = time.monotonic()
    try:
        from runtime import native_bridge
        if native_bridge.is_available():
            text = native_bridge.read_clipboard_text()
            if text is not None:
                return WindowsActionResult(
                    success=True, action="read_clipboard", verified=True,
                    data={"text": text, "length": len(text)},
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                )
    except Exception:
        pass
    try:
        import pyperclip
        text = str(pyperclip.paste() or "")
        return WindowsActionResult(
            success=True, action="read_clipboard", verified=True,
            data={"text": text, "length": len(text)},
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except Exception as exc:
        return WindowsActionResult(
            success=False, action="read_clipboard", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )


def write_clipboard(text: str) -> WindowsActionResult:
    """Write text to the Windows clipboard and verify via readback."""
    t0 = time.monotonic()
    written = False
    try:
        from runtime import native_bridge
        if native_bridge.is_available():
            written = bool(native_bridge.write_clipboard_text(text))
    except Exception:
        written = False

    if not written:
        try:
            import pyperclip
            pyperclip.copy(text)
            written = True
        except Exception as exc:
            audit_windows_action("write_clipboard", params={"length": len(text)}, success=False, error=str(exc))
            return WindowsActionResult(
                success=False, action="write_clipboard", error=str(exc),
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )

    rb = read_clipboard()
    verified = rb.success and (rb.data or {}).get("text") == text
    audit_windows_action("write_clipboard", params={"length": len(text)}, success=written, verified=verified)
    return WindowsActionResult(
        success=written, action="write_clipboard", verified=verified,
        data={"length": len(text)},
        duration_ms=(time.monotonic() - t0) * 1000.0,
    )


def get_startup_status() -> WindowsActionResult:
    """Check whether SAM is registered to launch on current-user Windows sign-in."""
    t0 = time.monotonic()
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_SUBKEY, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, _STARTUP_VALUE_NAME)
            return WindowsActionResult(
                success=True, action="startup_status", verified=True,
                data={"enabled": True, "command": str(val), "hive": "HKCU"},
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
    except FileNotFoundError:
        return WindowsActionResult(
            success=True, action="startup_status", verified=True,
            data={"enabled": False, "command": "", "hive": "HKCU"},
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except Exception as exc:
        return WindowsActionResult(
            success=False, action="startup_status", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )


def set_startup_enabled(enabled: bool, *, command: str | None = None) -> WindowsActionResult:
    """Enable or disable least-privilege HKCU Windows sign-in startup for SAM."""
    t0 = time.monotonic()
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_SUBKEY, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                if command:
                    cmd = command
                elif getattr(sys, "frozen", False):
                    cmd = f'"{sys.executable}"'
                else:
                    root = Path(__file__).resolve().parents[2]
                    desktop_py = root / "tools" / "launchers" / "sam_desktop.py"
                    cmd = f'"{sys.executable}" "{desktop_py}"'
                winreg.SetValueEx(key, _STARTUP_VALUE_NAME, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, _STARTUP_VALUE_NAME)
                except FileNotFoundError:
                    pass
        check = get_startup_status()
        verified = check.success and bool((check.data or {}).get("enabled")) == bool(enabled)
        audit_windows_action("set_startup", params={"enabled": enabled}, success=True, verified=verified)
        return WindowsActionResult(
            success=True, action="set_startup", verified=verified,
            data=check.data,
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except Exception as exc:
        audit_windows_action("set_startup", params={"enabled": enabled}, success=False, error=str(exc))
        return WindowsActionResult(
            success=False, action="set_startup", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
