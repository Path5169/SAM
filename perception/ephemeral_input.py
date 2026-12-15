"""perception/ephemeral_input.py

Explicit, Privacy-Safe Ephemeral Input Integrations (Phase 8C).

1. Clipboard:
   - Never polled or monitored in the background.
   - Read ONLY on explicit user trigger (`explicit_trigger=True`).
   - Detects content type (stack_trace, url, json, code, text).
   - Applies deterministic secret redaction (`security.redaction.redact_text`).
   - Ephemeral by default (`persist=False`).

2. Screen-Region Capture:
   - Configurable hotkey (`SAM_SNIP_HOTKEY`, default `ctrl+shift+s`).
   - Captures ONLY the user-selected region (`bbox`) on demand.
   - Runs local OCR or vision callback when provided; never records continuously.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from security.redaction import redact_text

_log = logging.getLogger("sam.perception.ephemeral_input")


@dataclass(frozen=True)
class EphemeralCapture:
    source: str                 # "clipboard" | "screen_region"
    content_type: str           # "stack_trace" | "url" | "json" | "code" | "text" | "image"
    text: str = ""
    image_path: str | None = None
    redaction_count: int = 0
    redacted_categories: tuple[str, ...] = ()
    persist: bool = False
    captured_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


def detect_content_type(text: str) -> str:
    """Classify clipboard or OCR text into a lightweight semantic category."""
    stripped = (text or "").strip()
    if not stripped:
        return "text"
    if "Traceback (most recent call last)" in stripped or re.search(r"^\s*File \".+\", line \d+", stripped, re.M):
        return "stack_trace"
    if re.match(r"^https?://\S+$", stripped, re.I):
        return "url"
    if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
        try:
            json.loads(stripped)
            return "json"
        except Exception:
            pass
    if re.search(r"(?:^|\n)\s*(?:def |class |import |from \S+ import |async def |function |const |let )", stripped):
        return "code"
    return "text"


def _default_clipboard_reader() -> str:
    """Read current Windows/desktop clipboard on explicit demand."""
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        try:
            return str(root.clipboard_get())
        finally:
            root.destroy()
    except Exception:
        pass
    if os.name == "nt":
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"],
            capture_output=True, text=True, timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode == 0:
            return res.stdout or ""
    raise RuntimeError("No clipboard provider available")


def read_clipboard_on_request(
    *,
    explicit_trigger: bool = False,
    reader: Callable[[], str] | None = None,
    persist: bool = False,
) -> EphemeralCapture:
    """Read clipboard ONLY when explicitly triggered; redact secrets before returning."""
    if not explicit_trigger:
        raise PermissionError("Clipboard access requires an explicit user trigger (explicit_trigger=True)")

    raw = (reader or _default_clipboard_reader)()
    redacted = redact_text(raw)
    ctype = detect_content_type(redacted.text)
    return EphemeralCapture(
        source="clipboard",
        content_type=ctype,
        text=redacted.text,
        redaction_count=redacted.redaction_count,
        redacted_categories=redacted.categories,
        persist=persist,
    )


def capture_screen_region(
    bbox: tuple[int, int, int, int],
    *,
    output_path: Path | None = None,
    ocr_fn: Callable[[Path], str] | None = None,
    persist: bool = False,
) -> EphemeralCapture:
    """Capture a specific screen region (left, top, right, bottom) on demand."""
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid screen region bbox: {bbox}")

    from PIL import ImageGrab  # type: ignore
    img = ImageGrab.grab(bbox=(x1, y1, x2, y2))

    saved_path: str | None = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path)
        saved_path = str(output_path)

    ocr_text = ""
    redaction_count = 0
    redacted_cats: tuple[str, ...] = ()
    if ocr_fn is not None and output_path is not None:
        raw_ocr = ocr_fn(output_path)
        red = redact_text(raw_ocr)
        ocr_text = red.text
        redaction_count = red.redaction_count
        redacted_cats = red.categories

    return EphemeralCapture(
        source="screen_region",
        content_type="image",
        text=ocr_text,
        image_path=saved_path,
        redaction_count=redaction_count,
        redacted_categories=redacted_cats,
        persist=persist,
        metadata={"bbox": list(bbox)},
    )


def configured_snip_hotkey() -> str:
    """Return the configured global hotkey for region snipping."""
    return os.environ.get("SAM_SNIP_HOTKEY", "ctrl+shift+s")


def _to_pynput_hotkey(spec: str) -> str:
    """Convert 'ctrl+shift+s' style spec into pynput '<ctrl>+<shift>+s' format."""
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    modifiers = {"ctrl", "alt", "shift", "cmd", "win", "super"}
    out = []
    for p in parts:
        if p == "win":
            p = "cmd"
        out.append(f"<{p}>" if p in modifiers else p)
    return "+".join(out)


def select_screen_region_interactive() -> tuple[int, int, int, int] | None:
    """Display a translucent fullscreen tkinter overlay for interactive mouse-drag region selection.

    Returns (x1, y1, x2, y2) or None if cancelled (Escape / zero-size drag).
    """
    import tkinter as tk

    coords: dict[str, int] = {}
    result: list[tuple[int, int, int, int] | None] = [None]

    root = tk.Tk()
    root.attributes("-fullscreen", True)
    root.attributes("-topmost", True)
    try:
        root.attributes("-alpha", 0.25)
    except Exception:
        pass
    root.configure(bg="black")
    canvas = tk.Canvas(root, cursor="cross", bg="black", highlightthickness=0)
    canvas.pack(fill=tk.BOTH, expand=True)
    rect_id: list[int | None] = [None]

    def _on_press(event: Any) -> None:
        coords["x1"] = int(event.x_root)
        coords["y1"] = int(event.y_root)
        if rect_id[0] is not None:
            canvas.delete(rect_id[0])
        rect_id[0] = canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#00FFAA", width=2
        )

    def _on_drag(event: Any) -> None:
        if rect_id[0] is not None and "x1" in coords:
            canvas.coords(rect_id[0], coords["x1"], coords["y1"], event.x, event.y)

    def _on_release(event: Any) -> None:
        x1 = min(coords.get("x1", 0), int(event.x_root))
        y1 = min(coords.get("y1", 0), int(event.y_root))
        x2 = max(coords.get("x1", 0), int(event.x_root))
        y2 = max(coords.get("y1", 0), int(event.y_root))
        if (x2 - x1) >= 8 and (y2 - y1) >= 8:
            result[0] = (x1, y1, x2, y2)
        root.quit()

    def _on_escape(_event: Any) -> None:
        result[0] = None
        root.quit()

    canvas.bind("<ButtonPress-1>", _on_press)
    canvas.bind("<B1-Motion>", _on_drag)
    canvas.bind("<ButtonRelease-1>", _on_release)
    root.bind("<Escape>", _on_escape)
    try:
        root.mainloop()
    finally:
        root.destroy()
    return result[0]


class GlobalSnipHotkeyListener:
    """Non-intrusive global hotkey listener for SAM_SNIP_HOTKEY using pynput."""

    def __init__(
        self,
        on_trigger: Callable[[], Any],
        *,
        hotkey: str | None = None,
    ) -> None:
        self.hotkey = hotkey or configured_snip_hotkey()
        self.on_trigger = on_trigger
        self._listener: Any = None

    def start(self) -> bool:
        if self._listener is not None:
            return True
        try:
            from pynput.keyboard import GlobalHotKeys  # type: ignore
            combo = _to_pynput_hotkey(self.hotkey)
            self._listener = GlobalHotKeys({combo: self.on_trigger})
            self._listener.start()
            _log.info("GlobalSnipHotkeyListener bound to %s (%s)", self.hotkey, combo)
            return True
        except Exception as exc:
            _log.warning("Could not bind global hotkey %s: %s", self.hotkey, exc)
            self._listener = None
            return False

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None

    @property
    def active(self) -> bool:
        return self._listener is not None
