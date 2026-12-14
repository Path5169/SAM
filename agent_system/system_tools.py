"""agent_system/system_tools.py

100% Free, 100% Local OS & Browser Introspection Tools for SAM.
Gives SAM real visibility into the local machine:
  - system.chrome_extensions : inspect installed Chrome/Edge/Brave extensions & enabled/working status
  - system.health            : CPU, RAM, GPU/VRAM, disk, battery, uptime
  - system.processes         : running processes sorted by CPU or RAM
  - system.installed_apps    : installed applications (Windows registry + Start Menu)
  - system.network_info      : local network interfaces and listening ports
  - system.search_files      : fast local filename & text-content search
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from .registry import ToolRegistry, ToolSpec

_log = logging.getLogger("sam.agent_system.system_tools")


def _resolve_i18n_name(raw_name: str, version_dir: Path, default_locale: str = "en") -> str:
    """Resolve Chrome __MSG_xxx__ manifest names using _locales messages.json."""
    if not raw_name or not raw_name.startswith("__MSG_") or not raw_name.endswith("__"):
        return raw_name or "Unknown Extension"
    key = raw_name[6:-2]
    locales_dir = version_dir / "_locales"
    if not locales_dir.is_dir():
        return raw_name
    candidates = [default_locale, "en", "en_US", "en_GB"]
    for loc in candidates:
        msg_file = locales_dir / loc / "messages.json"
        if msg_file.is_file():
            try:
                data = json.loads(msg_file.read_text(encoding="utf-8-sig", errors="replace"))
                for k, v in data.items():
                    if k.casefold() == key.casefold() and isinstance(v, dict) and v.get("message"):
                        return str(v["message"])
            except Exception:
                pass
    return raw_name


def _scan_chromium_extensions(browser_filter: str = "all") -> dict[str, Any]:
    """Read local Chromium-based browser extension manifests & Preferences on disk."""
    local_app = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    home = Path.home()
    if platform.system() == "Windows":
        browser_roots = {
            "chrome": local_app / "Google" / "Chrome" / "User Data",
            "edge": local_app / "Microsoft" / "Edge" / "User Data",
            "brave": local_app / "BraveSoftware" / "Brave-Browser" / "User Data",
        }
    elif platform.system() == "Darwin":
        support = home / "Library" / "Application Support"
        browser_roots = {
            "chrome": support / "Google" / "Chrome",
            "edge": support / "Microsoft Edge",
            "brave": support / "BraveSoftware" / "Brave-Browser",
        }
    else:
        cfg = home / ".config"
        browser_roots = {
            "chrome": cfg / "google-chrome",
            "edge": cfg / "microsoft-edge",
            "brave": cfg / "BraveSoftware" / "Brave-Browser",
        }

    filt = (browser_filter or "all").strip().lower()
    results: list[dict[str, Any]] = []
    scanned_profiles: list[str] = []

    for b_name, user_data in browser_roots.items():
        if filt not in ("all", "") and filt != b_name:
            continue
        if not user_data.is_dir():
            continue

        profile_dirs = [p for p in user_data.iterdir() if p.is_dir() and (p.name == "Default" or p.name.startswith("Profile "))]
        for prof in profile_dirs:
            ext_root = prof / "Extensions"
            if not ext_root.is_dir():
                continue
            scanned_profiles.append(f"{b_name}:{prof.name}")

            # Load Preferences to determine enabled/disabled state
            pref_settings: dict[str, Any] = {}
            for pref_name in ("Preferences", "Secure Preferences"):
                pref_file = prof / pref_name
                if pref_file.is_file():
                    try:
                        pdata = json.loads(pref_file.read_text(encoding="utf-8", errors="replace"))
                        exts = (pdata.get("extensions") or {}).get("settings") or {}
                        if isinstance(exts, dict):
                            pref_settings.update(exts)
                    except Exception:
                        pass

            for ext_dir in sorted(ext_root.iterdir()):
                if not ext_dir.is_dir() or ext_dir.name == "Temp":
                    continue
                ext_id = ext_dir.name
                versions = sorted([v for v in ext_dir.iterdir() if v.is_dir()], key=lambda p: p.name, reverse=True)
                if not versions:
                    results.append({
                        "browser": b_name,
                        "profile": prof.name,
                        "id": ext_id,
                        "name": ext_id,
                        "version": None,
                        "status": "broken_no_version_dir",
                        "working": False,
                    })
                    continue

                ver_dir = versions[0]
                manifest_path = ver_dir / "manifest.json"
                if not manifest_path.is_file():
                    results.append({
                        "browser": b_name,
                        "profile": prof.name,
                        "id": ext_id,
                        "name": ext_id,
                        "version": ver_dir.name,
                        "status": "broken_missing_manifest",
                        "working": False,
                    })
                    continue

                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig", errors="replace"))
                except Exception as exc:
                    results.append({
                        "browser": b_name,
                        "profile": prof.name,
                        "id": ext_id,
                        "name": ext_id,
                        "version": ver_dir.name,
                        "status": f"broken_invalid_manifest: {exc}",
                        "working": False,
                    })
                    continue

                raw_name = manifest.get("name", ext_id)
                default_loc = manifest.get("default_locale", "en")
                friendly_name = _resolve_i18n_name(raw_name, ver_dir, default_loc)

                pref_entry = pref_settings.get(ext_id, {}) if isinstance(pref_settings, dict) else {}
                state_val = pref_entry.get("state")
                # Chrome state: 1 = enabled, 0 = disabled; if absent in Preferences, manifest exists on disk
                if state_val == 1:
                    status = "enabled"
                    working = True
                elif state_val == 0:
                    status = "disabled"
                    working = False
                else:
                    status = "installed_untracked_state"
                    working = True

                # Skip internal Chrome built-in component extensions with ugly names unless requested
                perms = manifest.get("permissions") or []
                results.append({
                    "browser": b_name,
                    "profile": prof.name,
                    "id": ext_id,
                    "name": friendly_name,
                    "version": manifest.get("version") or ver_dir.name,
                    "manifest_version": manifest.get("manifest_version"),
                    "status": status,
                    "working": working,
                    "permissions_count": len(perms) if isinstance(perms, list) else 0,
                })

    enabled_count = sum(1 for r in results if r["status"] == "enabled")
    disabled_count = sum(1 for r in results if r["status"] == "disabled")
    broken_count = sum(1 for r in results if str(r["status"]).startswith("broken"))
    return {
        "scanned_profiles": scanned_profiles,
        "total_extensions": len(results),
        "enabled": enabled_count,
        "disabled": disabled_count,
        "broken": broken_count,
        "extensions": results,
    }


def _collect_system_health() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
    }
    try:
        import psutil
        vm = psutil.virtual_memory()
        info["cpu_percent"] = psutil.cpu_percent(interval=0.2)
        info["cpu_cores"] = psutil.cpu_count(logical=True)
        info["ram_used_gb"] = round(vm.used / (1024 ** 3), 2)
        info["ram_total_gb"] = round(vm.total / (1024 ** 3), 2)
        info["ram_percent"] = vm.percent
        info["uptime_hours"] = round((time.time() - psutil.boot_time()) / 3600.0, 2)
        batt = psutil.sensors_battery()
        if batt is not None:
            info["battery_percent"] = batt.percent
            info["power_plugged"] = batt.power_plugged
    except Exception as exc:
        info["psutil_error"] = str(exc)

    try:
        disk = shutil.disk_usage(str(Path.home()))
        info["disk_free_gb"] = round(disk.free / (1024 ** 3), 2)
        info["disk_total_gb"] = round(disk.total / (1024 ** 3), 2)
    except Exception:
        pass

    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 5:
                info["gpu"] = {
                    "name": parts[0],
                    "vram_used_mb": float(parts[1]),
                    "vram_total_mb": float(parts[2]),
                    "gpu_util_percent": float(parts[3]),
                    "temp_c": float(parts[4]),
                }
    except Exception:
        pass
    return info


def _list_processes(sort_by: str = "memory", name_filter: str = "", limit: int = 15) -> list[dict[str, Any]]:
    try:
        import psutil
    except ImportError:
        return [{"error": "psutil not installed"}]
    filt = (name_filter or "").strip().lower()
    procs: list[dict[str, Any]] = []
    for p in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent"]):
        try:
            pi = p.info
            pname = pi.get("name") or ""
            if filt and filt not in pname.lower():
                continue
            mem_mb = round((pi["memory_info"].rss if pi.get("memory_info") else 0) / (1024 * 1024), 1)
            procs.append({
                "pid": pi["pid"],
                "name": pname,
                "ram_mb": mem_mb,
                "cpu_percent": pi.get("cpu_percent") or 0.0,
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    key = "cpu_percent" if sort_by == "cpu" else "ram_mb"
    procs.sort(key=lambda x: x[key], reverse=True)
    return procs[: max(1, min(limit, 50))]


def _list_installed_apps(query: str = "", limit: int = 40) -> list[dict[str, str]]:
    apps: dict[str, dict[str, str]] = {}
    q = (query or "").strip().lower()
    if platform.system() == "Windows":
        try:
            import winreg
            reg_paths = [
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            ]
            for hive, subkey in reg_paths:
                try:
                    with winreg.OpenKey(hive, subkey) as key:
                        count = winreg.QueryInfoKey(key)[0]
                        for i in range(count):
                            try:
                                sname = winreg.EnumKey(key, i)
                                with winreg.OpenKey(key, sname) as item:
                                    name, _ = winreg.QueryValueEx(item, "DisplayName")
                                    name_str = str(name).strip()
                                    if not name_str or (q and q not in name_str.lower()):
                                        continue
                                    try:
                                        ver, _ = winreg.QueryValueEx(item, "DisplayVersion")
                                        ver_str = str(ver).strip()
                                    except OSError:
                                        ver_str = ""
                                    apps[name_str.lower()] = {"name": name_str, "version": ver_str}
                            except OSError:
                                continue
                except OSError:
                    continue
        except Exception:
            pass
    ordered = sorted(apps.values(), key=lambda a: a["name"].lower())
    return ordered[: max(1, min(limit, 100))]


def _collect_network_info() -> dict[str, Any]:
    try:
        import psutil
    except ImportError:
        return {"error": "psutil not installed"}
    interfaces: dict[str, list[str]] = {}
    for ifname, addrs in psutil.net_if_addrs().items():
        ips = [a.address for a in addrs if getattr(a.family, "name", "") in ("AF_INET", "AF_INET6")]
        if ips:
            interfaces[ifname] = ips
    listening: list[dict[str, Any]] = []
    try:
        for conn in psutil.net_connections(kind="inet"):
            if conn.status == "LISTEN" and conn.laddr:
                listening.append({
                    "ip": conn.laddr.ip,
                    "port": conn.laddr.port,
                    "pid": conn.pid,
                })
    except Exception:
        pass
    listening.sort(key=lambda x: x["port"])
    return {"interfaces": interfaces, "listening_ports": listening[:40]}


def _search_local_files(query: str, root: str = "", content_search: bool = False, max_results: int = 20) -> list[dict[str, Any]]:
    q = (query or "").strip().lower()
    if not q:
        return []
    roots = [Path(root)] if root else [
        Path.cwd(),
        Path.home() / "Desktop",
        Path.home() / "Documents",
        Path.home() / "Downloads",
    ]
    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", ".pytest_cache"}
    text_exts = {".py", ".ts", ".tsx", ".js", ".json", ".md", ".txt", ".yaml", ".yml", ".toml", ".ini", ".csv"}
    matches: list[dict[str, Any]] = []
    cap = max(1, min(max_results, 50))

    for base in roots:
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
            for fn in filenames:
                fpath = Path(dirpath) / fn
                name_hit = q in fn.lower()
                snippet = None
                if not name_hit and content_search and fpath.suffix.lower() in text_exts:
                    try:
                        if fpath.stat().st_size <= 262144:
                            text = fpath.read_text(encoding="utf-8", errors="replace")
                            idx = text.lower().find(q)
                            if idx != -1:
                                start = max(0, idx - 40)
                                snippet = text[start : idx + len(q) + 80].replace("\n", " ")
                    except Exception:
                        pass
                if name_hit or snippet is not None:
                    matches.append({
                        "path": str(fpath),
                        "match_type": "filename" if name_hit else "content",
                        "snippet": snippet,
                    })
                    if len(matches) >= cap:
                        return matches
    return matches


def register_system_tools(registry: ToolRegistry) -> list[str]:
    """Register local OS & browser introspection tools into ToolRegistry."""
    registered: list[str] = []

    async def _chrome_extensions(browser: str = "all") -> dict[str, Any]:
        return await asyncio.to_thread(_scan_chromium_extensions, browser)

    async def _health() -> dict[str, Any]:
        return await asyncio.to_thread(_collect_system_health)

    async def _processes(sort_by: str = "memory", name_filter: str = "", limit: int = 15) -> list[dict[str, Any]]:
        return await asyncio.to_thread(_list_processes, sort_by, name_filter, limit)

    async def _installed_apps(query: str = "", limit: int = 40) -> list[dict[str, str]]:
        return await asyncio.to_thread(_list_installed_apps, query, limit)

    async def _network_info() -> dict[str, Any]:
        return await asyncio.to_thread(_collect_network_info)

    async def _search_files(
        query: str,
        root: str = "",
        content_search: bool = False,
        max_results: int = 20,
    ) -> list[dict[str, Any]]:
        try:
            from runtime.native_bridge import is_native_available, search_files as native_search
            if is_native_available() and root.strip():
                hits = await asyncio.to_thread(
                    native_search,
                    root.strip(),
                    query,
                    max_results=max_results,
                    include_content=content_search,
                )
                if hits is not None:
                    return hits
        except Exception:
            pass
        return await asyncio.to_thread(_search_local_files, query, root, content_search, max_results)

    async def _active_window() -> dict[str, Any]:
        from runtime.native_bridge import get_active_window
        win = await asyncio.to_thread(get_active_window)
        return win or {"error": "No active foreground window detected"}

    async def _windows(limit: int = 25) -> list[dict[str, Any]]:
        from runtime.native_bridge import list_windows
        wins = await asyncio.to_thread(list_windows, limit)
        return wins or []

    async def _terminate_process(pid: int) -> dict[str, Any]:
        from runtime.native_bridge import terminate_process
        ok = await asyncio.to_thread(terminate_process, int(pid))
        return {"pid": int(pid), "terminated": bool(ok)}

    specs = [
        ToolSpec(
            name="system.chrome_extensions",
            description=(
                "Inspect installed Chrome, Edge, or Brave browser extensions locally on this device, "
                "returning each extension's name, ID, version, enabled/disabled status, and whether its manifest is valid and working."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "browser": {
                        "type": "string",
                        "enum": ["all", "chrome", "edge", "brave"],
                        "description": "Which local browser profile to inspect (default: 'all').",
                    }
                },
            },
            fn=_chrome_extensions,
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="read",
            timeout_seconds=15.0,
        ),
        ToolSpec(
            name="system.health",
            description="Check local device health: CPU usage, RAM, GPU/VRAM, disk space, battery, and uptime.",
            parameters={"type": "object", "properties": {}},
            fn=_health,
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="read",
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="system.processes",
            description="List running local processes sorted by memory or CPU usage, with optional name filter.",
            parameters={
                "type": "object",
                "properties": {
                    "sort_by": {"type": "string", "enum": ["memory", "cpu"]},
                    "name_filter": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                },
            },
            fn=_processes,
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="read",
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="system.installed_apps",
            description="List installed desktop applications on this machine, optionally filtered by query.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
            },
            fn=_installed_apps,
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="read",
            timeout_seconds=15.0,
        ),
        ToolSpec(
            name="system.network_info",
            description="Inspect local network interfaces and listening TCP ports on this device.",
            parameters={"type": "object", "properties": {}},
            fn=_network_info,
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="read",
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="system.search_files",
            description="Search local files by filename or text content across Desktop, Documents, Downloads, or a given root.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1},
                    "root": {"type": "string"},
                    "content_search": {"type": "boolean"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 50},
                },
                "required": ["query"],
            },
            fn=_search_files,
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="read",
            timeout_seconds=20.0,
        ),
        ToolSpec(
            name="system.active_window",
            description="Get the currently active foreground Windows desktop window (title, process name, PID).",
            parameters={"type": "object", "properties": {}},
            fn=_active_window,
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="read",
            timeout_seconds=5.0,
        ),
        ToolSpec(
            name="system.windows",
            description="List visible Windows desktop windows with their titles, process names, and PIDs.",
            parameters={
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100}},
            },
            fn=_windows,
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="read",
            timeout_seconds=5.0,
        ),
        ToolSpec(
            name="system.terminate_process",
            description="Terminate a running local process by PID (requires explicit user approval).",
            parameters={
                "type": "object",
                "properties": {"pid": {"type": "integer", "minimum": 1}},
                "required": ["pid"],
            },
            fn=_terminate_process,
            risk_tier="system_control",
            origin="builtin",
            graduated=True,
            idempotent=False,
            side_effect_class="process_control",
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="system.displays",
            description="List connected Windows monitors, resolution, work area, primary flag, and DPI scaling.",
            parameters={"type": "object", "properties": {}},
            fn=lambda: __import__("runtime.windows", fromlist=["get_windows_layer"]).get_windows_layer().list_displays(),
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="read",
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="system.audio_devices",
            description="Discover Windows audio devices and current master volume and mute status.",
            parameters={"type": "object", "properties": {}},
            fn=lambda: __import__("runtime.windows", fromlist=["get_windows_layer"]).get_windows_layer().list_audio_devices(),
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="read",
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="system.set_volume",
            description="Set Windows master audio volume (0-100) and/or mute state, with readback verification.",
            parameters={
                "type": "object",
                "properties": {
                    "volume_pct": {"type": "integer", "minimum": 0, "maximum": 100},
                    "mute": {"type": "boolean"},
                },
            },
            fn=lambda volume_pct=None, mute=None: __import__("runtime.windows", fromlist=["get_windows_layer"]).get_windows_layer().set_master_volume(volume_pct=volume_pct, mute=mute),
            risk_tier="reversible",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="audio_control",
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="system.startup_status",
            description="Check whether SAM is configured to start automatically on Windows sign-in (HKCU).",
            parameters={"type": "object", "properties": {}},
            fn=lambda: __import__("runtime.windows", fromlist=["get_windows_layer"]).get_windows_layer().get_startup_status(),
            risk_tier="read_only",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="read",
            timeout_seconds=5.0,
        ),
        ToolSpec(
            name="system.set_startup",
            description="Enable or disable SAM automatic launch on current-user Windows sign-in (requires approval).",
            parameters={
                "type": "object",
                "properties": {"enabled": {"type": "boolean"}},
                "required": ["enabled"],
            },
            fn=lambda enabled: __import__("runtime.windows", fromlist=["get_windows_layer"]).get_windows_layer().set_startup_enabled(bool(enabled)),
            risk_tier="system_control",
            origin="builtin",
            graduated=True,
            idempotent=True,
            side_effect_class="startup_config",
            timeout_seconds=5.0,
        ),
    ]

    for spec in specs:
        registry.register(spec, replace=True)
        registered.append(spec.name)

    _log.info("system_tools: registered %d local introspection tool(s)", len(registered))
    return registered
