"""Fast real-time desktop vision, GUI automation, app launching, and browser tools."""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import webbrowser
from pathlib import Path
from typing import Any

from .registry import ToolSpec

logger = logging.getLogger("sam.agent_system.desktop_tools")

_APP_ALIASES: dict[str, list[str]] = {
    "chrome": ["chrome.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"],
    "google chrome": ["chrome.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe"],
    "edge": ["msedge.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"],
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "explorer": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "cmd": ["cmd.exe"],
    "powershell": ["powershell.exe"],
    "terminal": ["wt.exe", "powershell.exe"],
    "windows terminal": ["wt.exe", "powershell.exe"],
    "vscode": ["code.cmd", "code", r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"],
    "vs code": ["code.cmd", "code", r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"],
    "code": ["code.cmd", "code", r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"],
    "paint": ["mspaint.exe"],
    "task manager": ["taskmgr.exe"],
    "taskmgr": ["taskmgr.exe"],
    "settings": ["ms-settings:"],
    "spotify": [r"%APPDATA%\Spotify\Spotify.exe"],
    "discord": [r"%LOCALAPPDATA%\Discord\Update.exe"],
}


def _resolve_app_target(name: str) -> str | None:
    raw = (name or "").strip().strip('"').strip("'")
    if not raw:
        return None
    key = raw.lower()
    candidates = _APP_ALIASES.get(key, [raw])
    for cand in candidates:
        expanded = os.path.expandvars(cand)
        if expanded.startswith("ms-"):
            return expanded
        if Path(expanded).is_file():
            return expanded
        found = shutil.which(expanded)
        if found:
            return found

    # Search Windows Start Menu shortcuts (.lnk)
    if os.name == "nt":
        roots = [
            Path(os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Start Menu\Programs")),
            Path(os.path.expandvars(r"%ProgramData%\Microsoft\Windows\Start Menu\Programs")),
        ]
        for root in roots:
            if not root.is_dir():
                continue
            for lnk in root.rglob("*.lnk"):
                if key in lnk.stem.lower():
                    return str(lnk)
    return None


def _get_pyautogui():
    import pyautogui  # type: ignore
    pyautogui.PAUSE = 0.03
    return pyautogui


def register_desktop_tools(registry: Any, *, screen_awareness: Any = None) -> int:
    """Register fast desktop vision, mouse/keyboard, app, and browser tools."""
    if registry is None:
        return 0

    def _click_sync(x: int, y: int, button: str = "left", clicks: int = 1) -> str:
        pag = _get_pyautogui()
        sw, sh = pag.size()
        cx = max(0, min(int(x), sw - 1))
        cy = max(0, min(int(y), sh - 1))
        pag.click(x=cx, y=cy, button=button, clicks=max(1, min(int(clicks), 3)))
        return f"Clicked {button} ({clicks}x) at ({cx}, {cy})."

    async def _tool_click(x: int, y: int, button: str = "left", clicks: int = 1) -> str:
        return await asyncio.to_thread(_click_sync, x, y, button, clicks)

    async def _tool_click_target(target: str) -> str:
        if screen_awareness is None:
            return "Screen awareness is not available."
        if not getattr(screen_awareness, "enabled", False):
            await screen_awareness.set_enabled(True)
        model = getattr(screen_awareness, "model", None)
        if not model:
            return "No local vision model is configured (set SAM_VISION_MODEL)."
        from runtime.awareness.service import _local_vision
        frame = await asyncio.to_thread(screen_awareness.capture_sized, 55, 960)
        if not frame:
            return "Could not capture the desktop screen."
        if isinstance(frame, dict):
            img_b64 = str(frame.get("frame") or "")
            cap_w = int(frame.get("width") or 0)
            cap_h = int(frame.get("height") or 0)
        else:
            img_b64, cap_w, cap_h = frame
        if not img_b64 or cap_w <= 0 or cap_h <= 0:
            return "Could not capture a valid desktop frame."
        raw = await asyncio.to_thread(
            _local_vision,
            img_b64,
            target[:200],
            model,
            screen_awareness.base_url,
            locate=True,
            max_tokens=120,
        )
        import json
        import re
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return f"Could not locate '{target}' on screen (model returned: {raw[:120]})."
        try:
            data = json.loads(m.group(0))
            conf = float(data.get("confidence", 0.0) or 0.0)
            if conf < 0.4:
                return f"Target '{target}' not found with enough confidence ({conf:.2f})."
            raw_x = float(data["x"])
            raw_y = float(data["y"])
        except (ValueError, KeyError, TypeError) as exc:
            return f"Could not parse coordinates for '{target}': {exc}"

        def _click_scaled() -> str:
            pag = _get_pyautogui()
            sw, sh = pag.size()
            px = int(round(raw_x * (sw / max(1, cap_w))))
            py = int(round(raw_y * (sh / max(1, cap_h))))
            return _click_sync(px, py, "left", 1)

        res = await asyncio.to_thread(_click_scaled)
        label = str(data.get("label") or target)
        return f"Located '{label}' (confidence={conf:.2f}) and {res}"

    def _type_text_sync(text: str, press_enter: bool = False) -> str:
        pag = _get_pyautogui()
        try:
            import pyperclip  # type: ignore
            pyperclip.copy(text)
            pag.hotkey("ctrl", "v")
        except Exception:
            pag.write(text, interval=0.01)
        if press_enter:
            pag.press("enter")
        return f"Typed {len(text)} character(s)" + (" and pressed Enter." if press_enter else ".")

    async def _tool_type_text(text: str, press_enter: bool = False) -> str:
        return await asyncio.to_thread(_type_text_sync, str(text), bool(press_enter))

    def _press_key_sync(keys: str) -> str:
        pag = _get_pyautogui()
        parts = [p.strip().lower() for p in str(keys).split("+") if p.strip()]
        if not parts:
            return "No key specified."
        if len(parts) == 1:
            pag.press(parts[0])
        else:
            pag.hotkey(*parts)
        return f"Pressed {'+'.join(parts)}."

    async def _tool_press_key(keys: str) -> str:
        return await asyncio.to_thread(_press_key_sync, keys)

    def _scroll_sync(amount: int, x: int | None = None, y: int | None = None) -> str:
        pag = _get_pyautogui()
        if x is not None and y is not None:
            pag.scroll(int(amount), x=int(x), y=int(y))
        else:
            pag.scroll(int(amount))
        return f"Scrolled {int(amount)} units."

    async def _tool_scroll(amount: int, x: int | None = None, y: int | None = None) -> str:
        return await asyncio.to_thread(_scroll_sync, amount, x, y)

    def _open_app_sync(app: str) -> str:
        from runtime.windows.apps_and_processes import open_app

        # Aliases are resolved here; the Windows layer launches and verifies.
        res = open_app(_resolve_app_target(app) or app)
        if not res.success:
            raise RuntimeError(res.error or f"Launch of '{app}' was not confirmed.")
        return f"Launched '{app}' (verified: {res.data['evidence']['evidence']})."

    async def _tool_open_app(app: str) -> str:
        return await asyncio.to_thread(_open_app_sync, app)

    def _close_app_sync(app: str) -> str:
        import time

        import psutil
        import win32con
        import win32gui
        import win32process

        stem = Path(_resolve_app_target(app) or app).stem.lower()
        # Closing Explorer's desktop window opens the Windows shutdown dialog.
        if stem in {"explorer", "sam"}:
            raise RuntimeError(f"Refusing to close '{app}'.")

        def _windows() -> list[int]:
            found: list[int] = []

            def _cb(hwnd: int, _extra: Any) -> None:
                if not (win32gui.IsWindowVisible(hwnd) and win32gui.GetWindowText(hwnd)):
                    return
                try:
                    pid = win32process.GetWindowThreadProcessId(hwnd)[1]
                    if Path(psutil.Process(pid).name()).stem.lower() == stem:
                        found.append(hwnd)
                except psutil.Error:
                    pass

            win32gui.EnumWindows(_cb, None)
            return found

        targets = _windows()
        if not targets:
            raise RuntimeError(f"No open window found for '{app}'.")
        for hwnd in targets:
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
        deadline = time.monotonic() + 5.0
        while _windows():
            if time.monotonic() >= deadline:
                raise RuntimeError(f"'{app}' is still open; it may be asking to save. Not force-closed.")
            time.sleep(0.25)
        return f"Closed '{app}' ({len(targets)} window(s), verified)."

    async def _tool_close_app(app: str) -> str:
        return await asyncio.to_thread(_close_app_sync, app)

    async def _tool_open_url(url: str) -> str:
        clean = str(url).strip()
        if not clean.startswith(("http://", "https://")):
            clean = "https://" + clean
        opened = await asyncio.to_thread(webbrowser.open, clean, 2)
        if not opened:
            raise RuntimeError(f"The system did not accept the request to open {clean}.")
        return f"Asked the default browser to open {clean}; page load not verified (use browser.open for that)."

    async def _tool_see_screen(question: str = "What is currently visible on the screen?") -> str:
        if screen_awareness is None:
            return "Screen awareness is unavailable."
        if not getattr(screen_awareness, "enabled", False):
            await screen_awareness.set_enabled(True)
        win = await asyncio.to_thread(screen_awareness.window)
        desc = await screen_awareness.describe(question)
        return f"Active window: {win or 'unknown'}\n{desc}"

    def _find_uia_window(uia: Any, window_title: str | None = None):
        if window_title:
            target = window_title.strip().lower()
            root = uia.GetRootControl()
            for child in root.GetChildren():
                name = (getattr(child, "Name", "") or "").lower()
                if target in name:
                    return child
        return uia.GetForegroundControl()

    def _ui_tree_sync(window_title: str | None = None, max_depth: int = 4) -> str:
        import uiautomation as uia  # type: ignore
        with uia.UIAutomationInitializerInThread():
            win = _find_uia_window(uia, window_title)
            if win is None:
                return "No matching window found."
            lines: list[str] = [f"Window: {getattr(win, 'Name', '')}"]
            interactive_types = {
                "ButtonControl", "EditControl", "MenuItemControl", "TabItemControl",
                "HyperlinkControl", "CheckBoxControl", "RadioButtonControl",
                "ComboBoxControl", "ListItemControl", "DocumentControl",
            }

            def _walk(ctrl: Any, depth: int) -> None:
                if len(lines) >= 60 or depth > max_depth:
                    return
                ctype = getattr(ctrl, "ControlTypeName", "")
                name = (getattr(ctrl, "Name", "") or "").strip()
                if name and (ctype in interactive_types or depth <= 2):
                    rect = getattr(ctrl, "BoundingRectangle", None)
                    pos = f" @({(rect.left + rect.right)//2},{(rect.top + rect.bottom)//2})" if rect else ""
                    lines.append(f"{'  ' * depth}- [{ctype}] {name[:80]}{pos}")
                try:
                    for ch in ctrl.GetChildren():
                        _walk(ch, depth + 1)
                except Exception:
                    pass

            _walk(win, 1)
            return "\n".join(lines)

    async def _tool_ui_tree(window_title: str | None = None, max_depth: int = 4) -> str:
        return await asyncio.to_thread(_ui_tree_sync, window_title, max(1, min(int(max_depth), 6)))

    def _ui_find_control(uia: Any, win: Any, name: str, control_type: str | None = None):
        target = name.strip().lower()
        ct_filter = control_type.strip().lower() if control_type else None
        queue: list[tuple[Any, int]] = [(win, 0)]
        best = None
        while queue:
            ctrl, depth = queue.pop(0)
            cname = (getattr(ctrl, "Name", "") or "").strip()
            ctype = (getattr(ctrl, "ControlTypeName", "") or "")
            if cname and (not ct_filter or ct_filter in ctype.lower()):
                low = cname.lower()
                if low == target:
                    return ctrl
                if target in low and best is None:
                    best = ctrl
            if depth < 6:
                try:
                    for ch in ctrl.GetChildren():
                        queue.append((ch, depth + 1))
                except Exception:
                    pass
        return best

    def _ui_click_sync(name: str, window_title: str | None = None, control_type: str | None = None) -> str:
        import uiautomation as uia  # type: ignore
        with uia.UIAutomationInitializerInThread():
            win = _find_uia_window(uia, window_title)
            if win is None:
                return "No matching window found."
            ctrl = _ui_find_control(uia, win, name, control_type)
            if ctrl is None:
                return f"Control '{name}' not found in '{getattr(win, 'Name', '')}'."
            try:
                win.SetFocus()
            except Exception:
                pass
            rect = getattr(ctrl, "BoundingRectangle", None)
            if rect and (rect.right > rect.left) and (rect.bottom > rect.top):
                cx = (rect.left + rect.right) // 2
                cy = (rect.top + rect.bottom) // 2
                return _click_sync(cx, cy, "left", 1) + f" (UIA: {getattr(ctrl, 'Name', name)})"
            ctrl.Click()
            return f"Clicked UIA control '{getattr(ctrl, 'Name', name)}'."

    async def _tool_ui_click(name: str, window_title: str | None = None, control_type: str | None = None) -> str:
        return await asyncio.to_thread(_ui_click_sync, name, window_title, control_type)

    def _ui_type_sync(name: str, text: str, window_title: str | None = None, press_enter: bool = False) -> str:
        res = _ui_click_sync(name, window_title, "Edit")
        if res.startswith(("No matching", "Control '")):
            res = _ui_click_sync(name, window_title, None)
        if res.startswith(("No matching", "Control '")):
            return res
        typed = _type_text_sync(text, press_enter)
        return f"{res} {typed}"

    async def _tool_ui_type(name: str, text: str, window_title: str | None = None, press_enter: bool = False) -> str:
        return await asyncio.to_thread(_ui_type_sync, name, text, window_title, press_enter)

    def _focus_window_sync(title: str) -> str:
        import uiautomation as uia  # type: ignore
        with uia.UIAutomationInitializerInThread():
            win = _find_uia_window(uia, title)
            if win is None:
                return f"Window '{title}' not found."
            try:
                win.SwitchToThisWindow()
            except Exception:
                try:
                    win.SetFocus()
                except Exception:
                    pass
            return f"Focused window: {getattr(win, 'Name', title)}"

    async def _tool_focus_window(title: str) -> str:
        return await asyncio.to_thread(_focus_window_sync, title)

    def _chrome_action_sync(action: str, value: str | None = None) -> str:
        act = (action or "").strip().lower()
        if act in {"open_url", "navigate", "goto"}:
            if not value:
                return "chrome_action navigate requires 'value' (URL)."
            clean = value.strip()
            if not clean.startswith(("http://", "https://")):
                clean = "https://" + clean
            webbrowser.open(clean, new=2)
            return f"Opened {clean} in browser."
        focus_res = _focus_window_sync("Chrome")
        if focus_res.startswith("Window '"):
            return focus_res
        pag = _get_pyautogui()
        if act == "new_tab":
            pag.hotkey("ctrl", "t")
            if value:
                clean = value.strip()
                if not clean.startswith(("http://", "https://")):
                    clean = "https://" + clean
                _type_text_sync(clean, press_enter=True)
                return f"Opened new tab to {clean}."
            return "Opened new Chrome tab."
        if act == "close_tab":
            pag.hotkey("ctrl", "w")
            return "Closed current Chrome tab."
        if act == "address":
            if not value:
                return "chrome_action address requires 'value'."
            pag.hotkey("ctrl", "l")
            return _type_text_sync(value, press_enter=True)
        if act == "click" and value:
            return _ui_click_sync(value, "Chrome")
        return f"Unknown chrome_action '{action}'. Use: open_url, new_tab, close_tab, address, click."

    async def _tool_chrome_action(action: str, value: str | None = None) -> str:
        return await asyncio.to_thread(_chrome_action_sync, action, value)

    def _media_control_sync(action: str) -> str:
        act = (action or "").strip().lower()
        mapping = {
            "play": "playpause",
            "pause": "playpause",
            "playpause": "playpause",
            "next": "nexttrack",
            "nexttrack": "nexttrack",
            "prev": "prevtrack",
            "previous": "prevtrack",
            "prevtrack": "prevtrack",
            "volup": "volumeup",
            "volumeup": "volumeup",
            "voldown": "volumedown",
            "volumedown": "volumedown",
            "mute": "volumemute",
            "unmute": "volumemute",
            "volumemute": "volumemute",
        }
        key = mapping.get(act)
        if not key:
            return f"Unknown media action '{action}'. Use: playpause, nexttrack, prevtrack, volumeup, volumedown, volumemute."
        pag = _get_pyautogui()
        pag.press(key)
        return f"Executed media control: {key}."

    async def _tool_media_control(action: str) -> str:
        return await asyncio.to_thread(_media_control_sync, action)

    def _clipboard_read_sync() -> str:
        import pyperclip  # type: ignore
        return pyperclip.paste() or "(clipboard is empty)"

    def _clipboard_write_sync(text: str) -> str:
        import pyperclip  # type: ignore
        pyperclip.copy(str(text))
        return f"Copied {len(str(text))} character(s) to clipboard."

    async def _tool_clipboard_read() -> str:
        return await asyncio.to_thread(_clipboard_read_sync)

    async def _tool_clipboard_write(text: str) -> str:
        return await asyncio.to_thread(_clipboard_write_sync, text)

    def _window_manage_sync(action: str, title: str | None = None) -> str:
        import uiautomation as uia  # type: ignore
        act = (action or "").strip().lower()
        with uia.UIAutomationInitializerInThread():
            win = _find_uia_window(uia, title)
            if win is None:
                return f"Window '{title or 'foreground'}' not found."
            wname = getattr(win, "Name", title or "window")
            if act == "minimize":
                win.Minimize()
            elif act == "maximize":
                win.Maximize()
            elif act == "restore":
                win.Restore()
            elif act == "close":
                win.Close()
            else:
                return f"Unknown window action '{action}'. Use: minimize, maximize, restore, close."
            return f"Window '{wname}' -> {act}."

    async def _tool_window_manage(action: str, title: str | None = None) -> str:
        return await asyncio.to_thread(_window_manage_sync, action, title)

    def _screenshot_save_sync(filename: str | None = None) -> str:
        import mss  # type: ignore
        from PIL import Image  # type: ignore
        from config.app_paths import data_root
        out_dir = data_root() / "data" / "screenshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename).name if filename else f"sam_shot_{int(asyncio.get_event_loop().time()) if False else __import__('time').time():.0f}.png"
        if not safe_name.lower().endswith(".png"):
            safe_name += ".png"
        out_path = out_dir / safe_name
        with mss.mss() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            raw = sct.grab(mon)
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
            img.save(out_path)
        return f"Saved screenshot to {out_path}"

    async def _tool_screenshot_save(filename: str | None = None) -> str:
        return await asyncio.to_thread(_screenshot_save_sync, filename)

    async def _tool_position_window(
        title: str,
        x: int | None = None,
        y: int | None = None,
        width: int | None = None,
        height: int | None = None,
        monitor_index: int | None = None,
        snap: str | None = None,
    ) -> dict[str, Any]:
        from runtime.windows import get_windows_layer
        res = await get_windows_layer().position_window(
            title, x=x, y=y, width=width, height=height, monitor_index=monitor_index, snap=snap
        )
        return res.to_dict()

    async def _tool_reveal_in_explorer(path: str) -> dict[str, Any]:
        from runtime.windows import get_windows_layer
        res = await get_windows_layer().reveal_in_explorer(path)
        return res.to_dict()

    async def _tool_notify_windows(title: str, message: str) -> dict[str, Any]:
        from runtime.windows import get_windows_layer
        res = await get_windows_layer().send_notification(title, message)
        return res.to_dict()

    specs = [
        ToolSpec(
            name="hand.click",
            description="Click at screen pixel coordinates (x, y).",
            parameters={
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "button": {"type": "string"},
                    "clicks": {"type": "integer"},
                },
                "required": ["x", "y"],
            },
            fn=_tool_click,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.click",
            description="Click at screen pixel coordinates (x, y) with left/right/middle button.",
            parameters={
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "button": {"type": "string"},
                    "clicks": {"type": "integer"},
                },
                "required": ["x", "y"],
            },
            fn=_tool_click,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.click_target",
            description="Visually locate a visible UI button/link/icon on screen and click it immediately.",
            parameters={
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            },
            fn=_tool_click_target,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.type_text",
            description="Type text into the currently focused window or input field, optionally pressing Enter.",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "press_enter": {"type": "boolean"},
                },
                "required": ["text"],
            },
            fn=_tool_type_text,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.press_key",
            description="Press a keyboard key or hotkey combo (e.g. 'enter', 'ctrl+l', 'alt+tab', 'playpause').",
            parameters={
                "type": "object",
                "properties": {"keys": {"type": "string"}},
                "required": ["keys"],
            },
            fn=_tool_press_key,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.scroll",
            description="Scroll the mouse wheel up (positive) or down (negative).",
            parameters={
                "type": "object",
                "properties": {
                    "amount": {"type": "integer"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                },
                "required": ["amount"],
            },
            fn=_tool_scroll,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.open_app",
            description="Open a Windows desktop application by name or path (e.g. 'chrome', 'notepad', 'vscode', 'spotify').",
            parameters={
                "type": "object",
                "properties": {"app": {"type": "string"}},
                "required": ["app"],
            },
            fn=_tool_open_app,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.close_app",
            description="Close an application's windows by app name (e.g. 'notepad', 'chrome'). Never force-kills.",
            parameters={
                "type": "object",
                "properties": {"app": {"type": "string"}},
                "required": ["app"],
            },
            fn=_tool_close_app,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.open_url",
            description="Open a URL in the user's web browser.",
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            fn=_tool_open_url,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.see_screen",
            description="See what is currently on the user's desktop screen and answer a question about it.",
            parameters={
                "type": "object",
                "properties": {"question": {"type": "string"}},
            },
            fn=_tool_see_screen,
            origin="builtin",
            risk_tier="read_only",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.ui_tree",
            description="Fast (<50ms, no vision model) read of interactive buttons, tabs, inputs, and menus in an open Windows app.",
            parameters={
                "type": "object",
                "properties": {
                    "window_title": {"type": "string"},
                    "max_depth": {"type": "integer"},
                },
            },
            fn=_tool_ui_tree,
            origin="builtin",
            risk_tier="read_only",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.ui_click",
            description="Fast (<50ms, no vision model) click on a named button, tab, link, or menu item in any open app.",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "window_title": {"type": "string"},
                    "control_type": {"type": "string"},
                },
                "required": ["name"],
            },
            fn=_tool_ui_click,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.ui_type",
            description="Fast click on a named input/edit box and type text into it (no vision model needed).",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "text": {"type": "string"},
                    "window_title": {"type": "string"},
                    "press_enter": {"type": "boolean"},
                },
                "required": ["name", "text"],
            },
            fn=_tool_ui_type,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.focus_window",
            description="Bring an open application window to the foreground by partial title.",
            parameters={
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
            fn=_tool_focus_window,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.chrome_action",
            description="Fast Chrome browser control: action='open_url'|'new_tab'|'close_tab'|'address'|'click', with optional value.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["action"],
            },
            fn=_tool_chrome_action,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.media_control",
            description="Control Windows media/volume: playpause, nexttrack, prevtrack, volumeup, volumedown, volumemute.",
            parameters={
                "type": "object",
                "properties": {"action": {"type": "string"}},
                "required": ["action"],
            },
            fn=_tool_media_control,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.clipboard_read",
            description="Read current text from the Windows clipboard.",
            parameters={"type": "object", "properties": {}},
            fn=_tool_clipboard_read,
            origin="builtin",
            risk_tier="read_only",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.clipboard_write",
            description="Copy text to the Windows clipboard.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            fn=_tool_clipboard_write,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.window_manage",
            description="Minimize, maximize, restore, or close an open Windows application window.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "title": {"type": "string"},
                },
                "required": ["action"],
            },
            fn=_tool_window_manage,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.screenshot_save",
            description="Capture a desktop screenshot and save it to data/screenshots/.",
            parameters={
                "type": "object",
                "properties": {"filename": {"type": "string"}},
            },
            fn=_tool_screenshot_save,
            origin="builtin",
            risk_tier="write",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.position_window",
            description="Move, resize, or snap a Windows application window (left, right, top, bottom, maximize) on a specific monitor.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                    "monitor_index": {"type": "integer"},
                    "snap": {"type": "string", "enum": ["left", "right", "top", "bottom", "maximize"]},
                },
                "required": ["title"],
            },
            fn=_tool_position_window,
            origin="builtin",
            risk_tier="reversible",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.reveal_in_explorer",
            description="Open Windows File Explorer and select the specified file or folder.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "minLength": 1}},
                "required": ["path"],
            },
            fn=_tool_reveal_in_explorer,
            origin="builtin",
            risk_tier="reversible",
            graduated=True,
        ),
        ToolSpec(
            name="desktop.notify_windows",
            description="Show a native Windows Toast notification.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "minLength": 1},
                    "message": {"type": "string", "minLength": 1},
                },
                "required": ["title", "message"],
            },
            fn=_tool_notify_windows,
            origin="builtin",
            risk_tier="reversible",
            graduated=True,
        ),
    ]

    count = 0
    for spec in specs:
        registry.register(spec, replace=True)
        count += 1
    logger.info("desktop_tools: registered %d desktop/GUI/browser tool(s)", count)
    return count
