"""SAM floating Orb as a per-pixel-alpha layered window.

True transparency: only the orb and its bubbles exist as pixels, so there is no
rectangular background at all (no colour key, no WebView2). Transparent areas
are also click-through. Pure Win32 via ctypes + Pillow, running on its own
thread with its own message loop. Failures are written to data/logs/orb.log
instead of being silently swallowed.
"""
from __future__ import annotations

import ctypes
import math
import os
import threading
import traceback
from ctypes import wintypes
from pathlib import Path
from typing import Any

SIZE = 280
CENTER = 140
ORB_R = 30
RING_R = 37
BUBBLE_DIST = 84
BUBBLE_R = 25
SS = 2  # supersampling factor for smooth edges

BG_DARK = (24, 24, 22)
BG_HOVER = (44, 43, 39)
ACCENT = (217, 138, 95)
ACCENT_BRIGHT = (240, 178, 138)
DANGER = (223, 119, 114)
TEXT_LIGHT = (236, 235, 228)

BUBBLES = [
    ("chat", "Chat", "Open Chat (Alt+C)", 0, -BUBBLE_DIST),
    ("core", "Core", "3D Neural Network", -73, -42),
    ("tasks", "Tasks", "Tasks & Approvals", 73, -42),
    ("conn", "Links", "Google & Devices", -73, 42),
    ("toggle", "Window", "Show / Hide Window", 73, 42),
    ("quit", "Quit", "Stop SAM Completely", 0, BUBBLE_DIST),
]
GLYPHS = {"chat": "\u2709", "core": "\u2726", "tasks": "\u2713", "conn": "\u26d3", "toggle": "\u25eb", "quit": "\u23fb"}

# Win32 constants
WS_POPUP = 0x80000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
SW_SHOWNOACTIVATE = 4
WM_CLOSE = 0x0010
WM_DESTROY = 0x0002
WM_SETCURSOR = 0x0020
WM_TIMER = 0x0113
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_MOUSELEAVE = 0x02A3
ULW_ALPHA = 0x00000002
SPI_GETWORKAREA = 0x0030
SWP_NOSIZE, SWP_NOZORDER, SWP_NOACTIVATE = 0x0001, 0x0004, 0x0010
TME_LEAVE = 0x00000002
IDC_ARROW, IDC_HAND = 32512, 32649


def _log(msg: str) -> None:
    try:
        try:
            from config.app_paths import data_root  # type: ignore

            folder = Path(data_root()) / "data" / "logs"
        except Exception:
            folder = Path(os.environ.get("TEMP", "."))
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "orb.log").open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
    except Exception:
        pass


def _blend(fg: tuple[int, int, int], bg: tuple[int, int, int], alpha: int) -> tuple[int, int, int]:
    a = alpha / 255.0
    return tuple(int(round(fg[i] * a + bg[i] * (1 - a))) for i in range(3))  # type: ignore[return-value]


class _OrbWindow:
    def __init__(self, orb_png: Path, api: Any) -> None:
        self.orb_png = orb_png
        self.api = api
        self.hwnd = None
        self.ready = threading.Event()
        self.ok = False
        self.opened = False
        self.hovered_key: str | None = None
        self.orb_hovered = False
        self.angle = 0.0
        self.pulse = 0.0
        self.dragging = False
        self.moved = False
        self.pressed: str | None = None
        self.tracking = False
        self.drag_mouse = (0, 0)
        self.drag_loc = (0, 0)
        self.orb_img = None
        self._orb_cache: dict[int, Any] = {}
        self._mask_cache: dict[int, Any] = {}
        self._wndproc = None

    # ------------------------------------------------------------------ public
    def start(self) -> bool:
        threading.Thread(target=self._thread_main, name="sam-orb", daemon=True).start()
        self.ready.wait(6.0)
        return self.ok

    def close_orb(self) -> None:
        try:
            if self.hwnd:
                self.u32.PostMessageW(self.hwnd, WM_CLOSE, 0, 0)
        except Exception:
            pass

    # ------------------------------------------------------------------ thread
    def _thread_main(self) -> None:
        try:
            self._run()
        except Exception:
            _log("orb thread crashed:\n" + traceback.format_exc())
        finally:
            self.ready.set()

    def _run(self) -> None:
        from PIL import Image, ImageChops, ImageDraw, ImageFont

        self.Image, self.ImageChops, self.ImageDraw = Image, ImageChops, ImageDraw

        u32 = ctypes.WinDLL("user32", use_last_error=True)
        g32 = ctypes.WinDLL("gdi32", use_last_error=True)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.u32 = u32
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [
                ("style", wintypes.UINT), ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HANDLE),
                ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HANDLE),
                ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR),
            ]

        class BLENDFUNCTION(ctypes.Structure):
            _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                        ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        class TRACKMOUSEEVENT(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                        ("hwndTrack", wintypes.HWND), ("dwHoverTime", wintypes.DWORD)]

        P = ctypes.POINTER
        u32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        u32.DefWindowProcW.restype = LRESULT
        u32.RegisterClassW.argtypes = [P(WNDCLASSW)]
        u32.RegisterClassW.restype = wintypes.ATOM
        u32.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
        ]
        u32.CreateWindowExW.restype = wintypes.HWND
        u32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        u32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p]
        u32.SetTimer.restype = ctypes.c_size_t
        u32.KillTimer.argtypes = [wintypes.HWND, ctypes.c_size_t]
        u32.GetMessageW.argtypes = [P(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        u32.GetMessageW.restype = ctypes.c_int
        u32.TranslateMessage.argtypes = [P(wintypes.MSG)]
        u32.DispatchMessageW.argtypes = [P(wintypes.MSG)]
        u32.DispatchMessageW.restype = LRESULT
        u32.PostQuitMessage.argtypes = [ctypes.c_int]
        u32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        u32.SetCapture.argtypes = [wintypes.HWND]
        u32.GetCursorPos.argtypes = [P(wintypes.POINT)]
        u32.GetWindowRect.argtypes = [wintypes.HWND, P(wintypes.RECT)]
        u32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, wintypes.UINT]
        u32.SetCursor.argtypes = [wintypes.HANDLE]
        u32.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
        u32.LoadCursorW.restype = wintypes.HANDLE
        u32.TrackMouseEvent.argtypes = [P(TRACKMOUSEEVENT)]
        u32.SystemParametersInfoW.argtypes = [wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT]
        u32.GetDC.argtypes = [wintypes.HWND]
        u32.GetDC.restype = wintypes.HDC
        u32.UpdateLayeredWindow.argtypes = [
            wintypes.HWND, wintypes.HDC, P(wintypes.POINT), P(wintypes.SIZE), wintypes.HDC,
            P(wintypes.POINT), wintypes.COLORREF, P(BLENDFUNCTION), wintypes.DWORD,
        ]
        u32.UpdateLayeredWindow.restype = wintypes.BOOL
        g32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        g32.CreateCompatibleDC.restype = wintypes.HDC
        g32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT,
                                         P(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
        g32.CreateDIBSection.restype = wintypes.HBITMAP
        g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HANDLE]
        g32.SelectObject.restype = wintypes.HANDLE
        g32.DeleteObject.argtypes = [wintypes.HANDLE]
        g32.DeleteDC.argtypes = [wintypes.HDC]
        k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        k32.GetModuleHandleW.restype = wintypes.HINSTANCE

        self._TRACK = TRACKMOUSEEVENT
        self._BLEND = BLENDFUNCTION

        # fonts + orb image
        def _font(names: list[str], size: int):
            for n in names:
                try:
                    return ImageFont.truetype(n, size)
                except Exception:
                    continue
            return ImageFont.load_default()

        self.font_label = _font(["segoeuib.ttf", "arialbd.ttf"], 11)
        self.font_tip = _font(["segoeui.ttf", "arial.ttf"], 11)
        self.font_icon = _font(["seguisym.ttf", "segoeui.ttf"], 15)
        try:
            if self.orb_png.is_file():
                self.orb_img = Image.open(self.orb_png).convert("RGBA")
            else:
                _log(f"orb image not found: {self.orb_png}")
        except Exception:
            _log("could not load orb image:\n" + traceback.format_exc())

        # window class + window
        hinst = k32.GetModuleHandleW(None)
        self._wndproc = WNDPROC(self._wndproc_py)
        wc = WNDCLASSW()
        wc.lpfnWndProc = self._wndproc
        wc.hInstance = hinst
        wc.hCursor = u32.LoadCursorW(None, ctypes.c_void_p(IDC_ARROW))
        wc.lpszClassName = "SAMOrbWindow"
        if not u32.RegisterClassW(ctypes.byref(wc)) and ctypes.get_last_error() != 1410:
            raise ctypes.WinError(ctypes.get_last_error())

        area = wintypes.RECT()
        u32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(area), 0)
        x = max(20, area.right - SIZE - 20)
        y = max(20, area.bottom - SIZE - 20)
        hwnd = u32.CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            "SAMOrbWindow", "SAM Orb", WS_POPUP, x, y, SIZE, SIZE, None, None, hinst, None,
        )
        if not hwnd:
            raise ctypes.WinError(ctypes.get_last_error())
        self.hwnd = hwnd

        # 32-bit top-down DIB we render into
        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth, bmi.biHeight = SIZE, -SIZE
        bmi.biPlanes, bmi.biBitCount, bmi.biCompression = 1, 32, 0
        screen_dc = u32.GetDC(None)
        self.mem_dc = g32.CreateCompatibleDC(screen_dc)
        bits = ctypes.c_void_p()
        self.dib = g32.CreateDIBSection(screen_dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        if not self.dib or not bits.value:
            raise RuntimeError("CreateDIBSection failed")
        self.bits = bits
        g32.SelectObject(self.mem_dc, self.dib)

        self._render()
        u32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
        u32.SetTimer(hwnd, 1, 33, None)
        self.ok = True
        self.ready.set()
        _log("orb started")

        msg = wintypes.MSG()
        while True:
            r = u32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if r in (0, -1):
                break
            u32.TranslateMessage(ctypes.byref(msg))
            u32.DispatchMessageW(ctypes.byref(msg))

        try:
            g32.DeleteObject(self.dib)
            g32.DeleteDC(self.mem_dc)
        except Exception:
            pass

    # ------------------------------------------------------------------ messages
    def _wndproc_py(self, hwnd, msg, wparam, lparam):
        try:
            return self._on_message(hwnd, msg, wparam, lparam)
        except Exception:
            _log("orb wndproc error:\n" + traceback.format_exc())
            return self.u32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _on_message(self, hwnd, msg, wparam, lparam):
        u32 = self.u32
        if msg == WM_TIMER:
            self.angle = (self.angle + (1.4 if self.opened else 0.55)) % 360.0
            self.pulse = (self.pulse + 0.08) % (math.pi * 2)
            self._render()
            return 0
        if msg in (WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP):
            x = ctypes.c_short(lparam & 0xFFFF).value
            y = ctypes.c_short((lparam >> 16) & 0xFFFF).value
            if msg == WM_MOUSEMOVE:
                self._mouse_move(hwnd, x, y)
            elif msg == WM_LBUTTONDOWN:
                self._mouse_down(hwnd, x, y)
            else:
                self._mouse_up(x, y)
            return 0
        if msg == WM_MOUSELEAVE:
            self.tracking = False
            self.hovered_key = None
            self.orb_hovered = False
            return 0
        if msg == WM_SETCURSOR:
            hand = self.hovered_key or self.orb_hovered or self.dragging
            u32.SetCursor(u32.LoadCursorW(None, ctypes.c_void_p(IDC_HAND if hand else IDC_ARROW)))
            return 1
        if msg == WM_DESTROY:
            u32.KillTimer(hwnd, 1)
            u32.PostQuitMessage(0)
            return 0
        return u32.DefWindowProcW(hwnd, msg, wparam, lparam)

    # ------------------------------------------------------------------ input
    def _hit_bubble(self, x: int, y: int) -> str | None:
        if not self.opened:
            return None
        for key, _l, _t, dx, dy in BUBBLES:
            bx, by = CENTER + dx, CENTER + dy
            if (x - bx) ** 2 + (y - by) ** 2 <= (BUBBLE_R + 2) ** 2:
                return key
        return None

    def _hit_orb(self, x: int, y: int) -> bool:
        return (x - CENTER) ** 2 + (y - CENTER) ** 2 <= (ORB_R + 6) ** 2

    def _mouse_down(self, hwnd, x: int, y: int) -> None:
        if self._hit_orb(x, y):
            pt = wintypes.POINT()
            rc = wintypes.RECT()
            self.u32.GetCursorPos(ctypes.byref(pt))
            self.u32.GetWindowRect(hwnd, ctypes.byref(rc))
            self.drag_mouse = (pt.x, pt.y)
            self.drag_loc = (rc.left, rc.top)
            self.dragging = True
            self.moved = False
            self.u32.SetCapture(hwnd)
        else:
            self.pressed = self._hit_bubble(x, y)

    def _mouse_move(self, hwnd, x: int, y: int) -> None:
        if not self.tracking:
            tme = self._TRACK(ctypes.sizeof(self._TRACK), TME_LEAVE, hwnd, 0)
            self.u32.TrackMouseEvent(ctypes.byref(tme))
            self.tracking = True
        if self.dragging:
            pt = wintypes.POINT()
            self.u32.GetCursorPos(ctypes.byref(pt))
            dx, dy = pt.x - self.drag_mouse[0], pt.y - self.drag_mouse[1]
            if abs(dx) > 4 or abs(dy) > 4:
                self.moved = True
            if self.moved:
                self.u32.SetWindowPos(hwnd, None, self.drag_loc[0] + dx, self.drag_loc[1] + dy, 0, 0,
                                      SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE)
            return
        bub = self._hit_bubble(x, y)
        self.hovered_key = bub
        self.orb_hovered = self._hit_orb(x, y) if bub is None else False

    def _mouse_up(self, x: int, y: int) -> None:
        if self.dragging:
            self.u32.ReleaseCapture()
            self.dragging = False
            if not self.moved:
                self.opened = not self.opened
                self.hovered_key = None
            self.moved = False
            return
        key = self._hit_bubble(x, y)
        if key and key == self.pressed:
            self.opened = False
            self.hovered_key = None
            self._dispatch(key)
        self.pressed = None

    def _dispatch(self, key: str) -> None:
        api = self.api
        if api is None:
            return

        def work() -> None:
            try:
                if key == "chat":
                    api.open_chat()
                elif key == "core":
                    api.open_view("overview")
                elif key == "tasks":
                    api.open_view("tasks")
                elif key == "conn":
                    api.open_view("connections")
                elif key == "toggle":
                    api.toggle_main()
                elif key == "quit":
                    api.quit_sam()
            except Exception:
                _log("orb action failed:\n" + traceback.format_exc())

        threading.Thread(target=work, name="sam-orb-action", daemon=True).start()

    # ------------------------------------------------------------------ drawing
    def _circle_mask(self, diameter: int):
        m = self._mask_cache.get(diameter)
        if m is None:
            m = self.Image.new("L", (diameter, diameter), 0)
            self.ImageDraw.Draw(m).ellipse((0, 0, diameter - 1, diameter - 1), fill=255)
            self._mask_cache[diameter] = m
        return m

    def _render(self) -> None:
        Image = self.Image
        S = SIZE * SS
        c = CENTER * SS
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = self.ImageDraw.Draw(img)

        # near-invisible disc so the area around the orb is clickable
        hr = (ORB_R + 6) * SS
        d.ellipse((c - hr, c - hr, c + hr, c + hr), fill=(0, 0, 0, 3))

        # rotating dashed halo ring
        rr = (RING_R + (4 if self.opened else 0)) * SS
        ring_alpha = 200 if (self.opened or self.orb_hovered) else int(115 + 55 * math.sin(self.pulse))
        start = -self.angle * 0.7
        for i in range(0, 360, 24):
            d.arc((c - rr, c - rr, c + rr, c + rr), start + i, start + i + 15,
                  fill=ACCENT + (ring_alpha,), width=max(1, int(1.6 * SS)))

        # bubbles
        labels = []
        if self.opened:
            for key, label, _tip, dx, dy in BUBBLES:
                bx, by = c + dx * SS, c + dy * SS
                hov = self.hovered_key == key
                quit_b = key == "quit"
                fill = BG_HOVER if hov else BG_DARK
                if hov:
                    border = DANGER if quit_b else ACCENT_BRIGHT
                    fg = border
                else:
                    border = _blend(ACCENT, fill, 145)
                    fg = TEXT_LIGHT
                br = BUBBLE_R * SS
                d.ellipse((bx - br, by - br, bx + br, by + br), fill=fill + (255,),
                          outline=border + (255,), width=max(1, int((1.5 if hov else 1.1) * SS)))
                labels.append((bx // SS, by // SS, GLYPHS.get(key, "\u2022"), label, fg))

        # the orb itself
        orb_r = ORB_R + (2 if (self.orb_hovered or self.opened) else 0)
        r = orb_r * SS
        if self.orb_img is not None:
            base = self._orb_cache.get(orb_r)
            if base is None:
                base = self.orb_img.resize((2 * r, 2 * r), Image.LANCZOS)
                self._orb_cache[orb_r] = base
            rot = base.rotate(-self.angle, resample=Image.BICUBIC)
            alpha = self.ImageChops.multiply(rot.getchannel("A"), self._circle_mask(2 * r))
            rot.putalpha(alpha)
            img.alpha_composite(rot, (c - r, c - r))
        else:
            d.ellipse((c - r, c - r, c + r, c + r), fill=(201, 116, 72, 255))
        edge = ACCENT_BRIGHT if (self.orb_hovered or self.opened) else ACCENT
        d.ellipse((c - r, c - r, c + r, c + r), outline=edge + (255,), width=max(1, int(1.8 * SS)))

        # downscale for smooth edges, then draw crisp text
        img = img.resize((SIZE, SIZE), Image.LANCZOS)
        t = self.ImageDraw.Draw(img)
        for bx, by, glyph, label, fg in labels:
            t.text((bx, by - 7), glyph, font=self.font_icon, fill=fg + (255,), anchor="mm")
            t.text((bx, by + 10), label, font=self.font_label, fill=fg + (255,), anchor="mm")
        if self.opened and self.hovered_key:
            tip = next((tp for k, _l, tp, _x, _y in BUBBLES if k == self.hovered_key), "")
            if tip:
                t.rectangle((40, SIZE - 26, SIZE - 40, SIZE - 4), fill=BG_DARK + (255,), outline=ACCENT + (255,))
                t.text((SIZE // 2, SIZE - 15), tip, font=self.font_tip, fill=TEXT_LIGHT + (255,), anchor="mm")

        # premultiplied BGRA straight into the DIB, then present
        r_, g_, b_, a_ = img.convert("RGBa").split()
        data = Image.merge("RGBA", (b_, g_, r_, a_)).tobytes()
        ctypes.memmove(self.bits, data, len(data))
        size = wintypes.SIZE(SIZE, SIZE)
        src = wintypes.POINT(0, 0)
        blend = self._BLEND(0, 0, 255, 1)  # AC_SRC_OVER, per-pixel alpha
        self.u32.UpdateLayeredWindow(self.hwnd, None, None, ctypes.byref(size), self.mem_dc,
                                     ctypes.byref(src), 0, ctypes.byref(blend), ULW_ALPHA)


def create_native_orb(orb_png: Path, api: Any) -> dict[str, Any] | None:
    """Create the floating orb. Same signature/return shape as native_orb.create_native_orb."""
    if os.name != "nt":
        return None
    try:
        win = _OrbWindow(Path(orb_png), api)
        if win.start():
            return {"form": win}
        _log("orb did not start within 6s (see lines above in orb.log)")
    except Exception:
        _log("create_native_orb failed:\n" + traceback.format_exc())
    return None
