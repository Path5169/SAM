"""Live open/close check against the real Windows desktop. Run by hand: python outputs/live_app_check.py"""
import asyncio
import sys

sys.path.insert(0, ".")
import psutil

from agent_system.desktop_tools import register_desktop_tools
from agent_system.registry import ToolRegistry


async def main() -> None:
    if any((p.info["name"] or "").lower() == "notepad.exe" for p in psutil.process_iter(["name"])):
        print("SKIP: Notepad is already open")
        return
    registry = ToolRegistry()
    register_desktop_tools(registry)
    for tool in ("desktop.open_app", "desktop.close_app"):
        try:
            print(tool, "->", await registry.invoke(tool, app="notepad"))
        except Exception as exc:
            print(tool, "FAILED:", exc)


asyncio.run(main())
