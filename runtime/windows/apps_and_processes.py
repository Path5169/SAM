"""Windows application discovery, safe launching, and process lifecycle."""
from __future__ import annotations

import os
import shutil
import subprocess
import time
import webbrowser
import winreg
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psutil

from .models import WindowsActionResult, audit_windows_action

_PROTECTED_PROCESS_NAMES = frozenset({
    "system", "system idle process", "registry", "smss.exe", "csrss.exe",
    "wininit.exe", "services.exe", "lsass.exe", "svchost.exe", "winlogon.exe",
    "dwm.exe", "explorer.exe",
})

_APP_ALIASES: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "paint": ["mspaint.exe"],
    "explorer": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "cmd": ["cmd.exe"],
    "terminal": ["wt.exe", "powershell.exe"],
    "powershell": ["powershell.exe"],
    "chrome": ["chrome.exe"],
    "google chrome": ["chrome.exe"],
    "edge": ["msedge.exe"],
    "microsoft edge": ["msedge.exe"],
    "firefox": ["firefox.exe"],
    "vscode": ["Code.exe", "code"],
    "vs code": ["Code.exe", "code"],
    "spotify": ["Spotify.exe"],
    "discord": ["Discord.exe"],
    "slack": ["slack.exe"],
    "task manager": ["taskmgr.exe"],
    "settings": ["ms-settings:"],
}


def list_installed_apps(*, query: str = "", limit: int = 80) -> list[dict[str, Any]]:
    """Discover installed Windows applications from Uninstall hives and App Paths."""
    q = (query or "").strip().lower()
    seen: set[str] = set()
    apps: list[dict[str, Any]] = []

    uninstall_roots = [
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    ]
    for hive, subkey in uninstall_roots:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                count = winreg.QueryInfoKey(key)[0]
                for i in range(count):
                    try:
                        name_key = winreg.EnumKey(key, i)
                        with winreg.OpenKey(key, name_key) as app_key:
                            name = str(winreg.QueryValueEx(app_key, "DisplayName")[0]).strip()
                            if not name or name.lower() in seen:
                                continue
                            if q and q not in name.lower():
                                continue
                            version = ""
                            publisher = ""
                            install_loc = ""
                            try:
                                version = str(winreg.QueryValueEx(app_key, "DisplayVersion")[0]).strip()
                            except OSError:
                                pass
                            try:
                                publisher = str(winreg.QueryValueEx(app_key, "Publisher")[0]).strip()
                            except OSError:
                                pass
                            try:
                                install_loc = str(winreg.QueryValueEx(app_key, "InstallLocation")[0]).strip()
                            except OSError:
                                pass
                            seen.add(name.lower())
                            apps.append({
                                "name": name,
                                "version": version,
                                "publisher": publisher,
                                "install_location": install_loc,
                                "source": "winreg_uninstall",
                            })
                            if len(apps) >= limit:
                                return apps
                    except OSError:
                        continue
        except OSError:
            continue
    return apps


def _resolve_app_target(app_name: str) -> str | None:
    raw = (app_name or "").strip()
    if not raw:
        return None
    low = raw.lower()
    candidates = list(_APP_ALIASES.get(low, [raw]))
    for cand in candidates:
        if cand.endswith(":"):
            return cand
        resolved = shutil.which(cand)
        if resolved:
            return resolved
        # Check Windows App Paths registry
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            for suffix in (cand, f"{cand}.exe") if not cand.lower().endswith(".exe") else (cand,):
                try:
                    with winreg.OpenKey(hive, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{suffix}") as k:
                        val = str(winreg.QueryValueEx(k, "")[0]).strip().strip('"')
                        if val and Path(val).exists():
                            return val
                except OSError:
                    continue
    # Scan Start Menu .lnk shortcuts
    start_dirs = [
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    ]
    for sdir in start_dirs:
        if not sdir.is_dir():
            continue
        for lnk in sdir.rglob("*.lnk"):
            if low in lnk.stem.lower():
                return str(lnk)
    return None


def open_app(app_name: str, *, args: list[str] | None = None) -> WindowsActionResult:
    """Safely launch an installed Windows application and verify process/window startup."""
    t0 = time.monotonic()
    target = _resolve_app_target(app_name)
    if not target:
        res = WindowsActionResult(
            success=False, action="open_app",
            error=f"Could not locate application '{app_name}'.",
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
        audit_windows_action("open_app", params={"app": app_name}, success=False, error=res.error)
        return res
    try:
        from .launch_verify import verify_app_launch, visible_window_handles

        before = visible_window_handles()
        started_at = time.time()
        method = "startfile" if (target.endswith(":") or target.lower().endswith(".lnk")) else "popen"
        pid = None
        if method == "startfile":
            os.startfile(target)  # noqa: S606
        else:
            proc = subprocess.Popen(
                [target, *(args or [])],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            pid = proc.pid
        evidence = verify_app_launch(target, started_at=started_at, before_windows=before)
        verified = bool(evidence.get("verified"))
        err = None if verified else (
            f"Launch of '{app_name}' was requested but not confirmed: {evidence.get('detail')}. "
            "It may be slow to start or blocked; check before retrying.")
        audit_windows_action("open_app", params={"app": app_name, "target": target, "pid": pid},
                             success=verified, verified=verified, error=err)
        return WindowsActionResult(
            success=verified, action="open_app", verified=verified, error=err,
            data={"app": app_name, "target": target, "pid": pid, "method": method, "evidence": evidence},
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except Exception as exc:
        audit_windows_action("open_app", params={"app": app_name, "target": target}, success=False, error=str(exc))
        return WindowsActionResult(
            success=False, action="open_app", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )


def open_url(url: str) -> WindowsActionResult:
    """Open an http/https URL in the user's default browser."""
    t0 = time.monotonic()
    parsed = urlparse((url or "").strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return WindowsActionResult(
            success=False, action="open_url",
            error="Only valid http:// or https:// URLs are allowed.",
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    try:
        opened = bool(webbrowser.open(url, new=2))
        audit_windows_action("open_url", params={"url": url}, success=opened, verified=opened)
        return WindowsActionResult(
            success=opened, action="open_url", verified=opened,
            data={"url": url},
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except Exception as exc:
        audit_windows_action("open_url", params={"url": url}, success=False, error=str(exc))
        return WindowsActionResult(
            success=False, action="open_url", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )


def list_processes(*, filter_name: str = "", limit: int = 40) -> list[dict[str, Any]]:
    """List running Windows processes sorted by memory/CPU."""
    needle = (filter_name or "").strip().lower()
    rows: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "cpu_percent", "memory_info", "status"]):
        try:
            info = proc.info
            name = str(info.get("name") or "")
            if needle and needle not in name.lower():
                continue
            mem_mb = round((info["memory_info"].rss / (1024 * 1024)) if info.get("memory_info") else 0.0, 1)
            rows.append({
                "pid": int(info["pid"]),
                "name": name,
                "memory_mb": mem_mb,
                "cpu_percent": float(info.get("cpu_percent") or 0.0),
                "status": str(info.get("status") or ""),
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    rows.sort(key=lambda r: r["memory_mb"], reverse=True)
    return rows[: max(1, min(int(limit), 200))]


def terminate_process(pid: int) -> WindowsActionResult:
    """Safely terminate a non-critical user process and verify exit."""
    t0 = time.monotonic()
    if pid in (0, 4) or pid == os.getpid():
        return WindowsActionResult(
            success=False, action="terminate_process",
            error=f"Refusing to terminate protected PID {pid}.",
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    try:
        proc = psutil.Process(int(pid))
        pname = proc.name()
        if pname.lower() in _PROTECTED_PROCESS_NAMES:
            return WindowsActionResult(
                success=False, action="terminate_process",
                error=f"Refusing to terminate critical Windows process '{pname}'.",
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except psutil.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
        verified = not psutil.pid_exists(int(pid))
        audit_windows_action("terminate_process", params={"pid": pid, "name": pname}, success=True, verified=verified)
        return WindowsActionResult(
            success=True, action="terminate_process", verified=verified,
            data={"pid": pid, "name": pname},
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except psutil.NoSuchProcess:
        return WindowsActionResult(
            success=False, action="terminate_process", error=f"Process PID {pid} not found.",
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except Exception as exc:
        audit_windows_action("terminate_process", params={"pid": pid}, success=False, error=str(exc))
        return WindowsActionResult(
            success=False, action="terminate_process", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
