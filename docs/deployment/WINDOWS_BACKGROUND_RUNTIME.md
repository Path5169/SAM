# SAM Desktop Background Runtime (Windows 11 / HP Victus)

## Architecture: Background Runtime vs. Interactive Session Agent

Windows isolates background services in **Session 0**, which cannot access the user's desktop, foreground windows, or GUI applications. SAM splits desktop execution into two cooperating processes:

1. **Background Runtime (`runtime/background/supervisor.py` -> `sam.py --web`)**:
   - Task orchestration (`TaskEngine` + `SQLiteTaskStore`)
   - Networking & WebSocket server (`runtime/ui_bridge/server.py`)
   - Memory & Knowledge Graph (`MemoryManager`)
   - Hardware, thermal, power & Ollama monitoring (`runtime/background/hardware_monitor.py`)
   - Crash recovery with exponential backoff + heartbeat (`data/runtime_heartbeat.json`)
2. **Interactive User Session Agent (`runtime/session_agent/agent.py`)**:
   - Runs in the user's logged-in desktop session
   - Probes lock/Session-0 state (`OpenInputDesktop`) before every GUI call
   - Communicates with the Background Runtime over HMAC-SHA256 authenticated loopback IPC (`127.0.0.1:8901`)
   - When the laptop is locked or no interactive desktop is present, reports `desktop_locked_or_unavailable` accurately and never fabricates GUI actions.

## 1. Configure Closed-Lid Operation (Plugged In)

Inspect current settings without changing anything:

```powershell
.\scripts\windows\configure_power.ps1 -Verify
```

Apply closed-lid plugged-in configuration (`AC Lid Action = Do Nothing`, `AC Standby = Never`):

```powershell
.\scripts\windows\configure_power.ps1
```

> **Thermal note for HP Victus (i5-14th Gen + RTX 4050):** Keep the laptop on a hard, flat surface with unobstructed rear/bottom vents when running local LLMs with the lid closed. Battery (`DC`) lid-close remains Sleep by default for safety.

## 2. Enable Automatic Startup & Crash Recovery

Register Windows Task Scheduler tasks for both `SAM-Background-Runtime` and `SAM-Session-Agent`:

```powershell
.\scripts\windows\install_autostart.ps1
```

To remove the scheduled tasks:

```powershell
.\scripts\windows\install_autostart.ps1 -Uninstall
```
