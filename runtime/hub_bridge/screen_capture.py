"""runtime.hub_bridge.screen_capture: mss + Pillow screen capture."""
from __future__ import annotations
import base64, io, logging
log = logging.getLogger("runtime.hub_bridge.screen_capture")
try:    import mss;          _MSS = True
except: _MSS = False;        log.warning("mss not installed: screen capture disabled.")
try:    from PIL import Image; _PIL = True
except: _PIL = False;          log.warning("Pillow not installed: screen capture disabled.")
_OK = _MSS and _PIL

def capture_frame_with_size(quality: int = 30, max_width: int = 1280) -> dict | None:
    if not _OK: return None
    try:
        with mss.mss() as s:
            # mss monitor 0 is the virtual desktop; monitor 1 is only the
            # primary display and misses targets on secondary monitors.
            try:
                shot = s.grab(s.monitors[0])
            except Exception:
                if len(s.monitors) > 1:
                    shot = s.grab(s.monitors[1])
                else:
                    raise
        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        if img.width > max_width:
            img = img.resize((max_width, int(img.height*max_width/img.width)), Image.LANCZOS)
        buf = io.BytesIO(); img.save(buf, format="JPEG", quality=quality, optimize=True)
        return {"frame": base64.b64encode(buf.getvalue()).decode(),
                "width": img.width, "height": img.height,
                "desktop_width": shot.width, "desktop_height": shot.height,
                "left": shot.left, "top": shot.top}
    except Exception as e:
        log.warning("Capture failed: %s", e); return None

def capture_frame(quality: int = 30, max_width: int = 1280) -> str | None:
    captured = capture_frame_with_size(quality, max_width)
    return captured["frame"] if captured else None

def is_available() -> bool: return _OK
