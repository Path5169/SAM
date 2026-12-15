"""Native transparent WinForms floating Orb for SAM (zero WebView2 background box)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def create_native_orb(orb_png: Path, api: Any) -> dict[str, Any] | None:
    """Create and show a frameless, truly transparent circular WinForms Orb."""
    try:
        import clr  # type: ignore

        clr.AddReference("System.Windows.Forms")
        clr.AddReference("System.Drawing")
        import System.Drawing as Drawing  # type: ignore
        import System.Drawing.Drawing2D as Drawing2D  # type: ignore
        import System.Windows.Forms as WinForms  # type: ignore
    except Exception:
        return None

    TRANSPARENT_KEY = Drawing.Color.FromArgb(1, 2, 3)
    BG_DARK = Drawing.Color.FromArgb(24, 24, 22)
    BG_HOVER = Drawing.Color.FromArgb(44, 43, 39)
    ACCENT = Drawing.Color.FromArgb(217, 138, 95)
    ACCENT_BRIGHT = Drawing.Color.FromArgb(240, 178, 138)
    DANGER = Drawing.Color.FromArgb(223, 119, 114)
    TEXT_LIGHT = Drawing.Color.FromArgb(236, 235, 228)

    SIZE = 280
    CENTER = 140
    ORB_R = 30
    RING_R = 37
    BUBBLE_DIST = 84
    BUBBLE_R = 25

    BUBBLES = [
        ("chat", "Chat", "Open Chat (Alt+C)", 0, -BUBBLE_DIST),
        ("core", "Core", "3D Neural Network", -73, -42),
        ("tasks", "Tasks", "Tasks & Approvals", 73, -42),
        ("conn", "Links", "Google & Devices", -73, 42),
        ("toggle", "Window", "Show / Hide Window", 73, 42),
        ("quit", "Quit", "Stop SAM Completely", 0, BUBBLE_DIST),
    ]

    orb_bmp = None
    if orb_png.is_file():
        try:
            orb_bmp = Drawing.Bitmap(str(orb_png))
        except Exception:
            orb_bmp = None

    class _OrbForm(WinForms.Form):
        def __init__(self) -> None:
            super().__init__()
            self.Text = "SAM Orb"
            self.FormBorderStyle = getattr(WinForms.FormBorderStyle, "None")
            self.ShowInTaskbar = False
            self.TopMost = True
            self.StartPosition = WinForms.FormStartPosition.Manual
            self.AutoScaleMode = getattr(WinForms.AutoScaleMode, "None")
            self.ClientSize = Drawing.Size(SIZE, SIZE)
            self.BackColor = TRANSPARENT_KEY
            self.TransparencyKey = TRANSPARENT_KEY
            self.DoubleBuffered = True

            screen = WinForms.Screen.PrimaryScreen.WorkingArea
            self.Location = Drawing.Point(max(20, screen.Right - SIZE - 20), max(20, screen.Bottom - SIZE - 20))

            self.opened = False
            self.hovered_key: str | None = None
            self.orb_hovered = False
            self.angle = 0.0
            self.pulse = 0.0
            self.dragging = False
            self.moved = False
            self.drag_start_mouse = Drawing.Point(0, 0)
            self.drag_start_loc = self.Location

            self.font_label = Drawing.Font("Segoe UI", 8.5, Drawing.FontStyle.Bold)
            self.font_tip = Drawing.Font("Segoe UI", 8.5, Drawing.FontStyle.Regular)
            self.font_icon = Drawing.Font("Segoe UI Symbol", 11.0, Drawing.FontStyle.Regular)

            self.timer = WinForms.Timer()
            self.timer.Interval = 33
            self.timer.Tick += self._on_tick
            self.timer.Start()

            self.Paint += self._on_paint
            self.MouseDown += self._on_mouse_down
            self.MouseMove += self._on_mouse_move
            self.MouseUp += self._on_mouse_up
            self.MouseLeave += self._on_mouse_leave

        def _on_tick(self, sender, args) -> None:  # noqa: ARG002
            self.angle = (self.angle + (1.4 if self.opened else 0.55)) % 360.0
            self.pulse = (self.pulse + 0.08) % (math.pi * 2)
            self.Invalidate()

        def _hit_bubble(self, x: int, y: int) -> str | None:
            if not self.opened:
                return None
            for key, _lbl, _tip, dx, dy in BUBBLES:
                bx, by = CENTER + dx, CENTER + dy
                if (x - bx) ** 2 + (y - by) ** 2 <= (BUBBLE_R + 2) ** 2:
                    return key
            return None

        def _hit_orb(self, x: int, y: int) -> bool:
            return (x - CENTER) ** 2 + (y - CENTER) ** 2 <= (ORB_R + 6) ** 2

        def _on_mouse_down(self, sender, e) -> None:  # noqa: ARG002
            if e.Button != WinForms.MouseButtons.Left:
                return
            if self._hit_orb(e.X, e.Y):
                self.dragging = True
                self.moved = False
                self.drag_start_mouse = WinForms.Cursor.Position
                self.drag_start_loc = self.Location

        def _on_mouse_move(self, sender, e) -> None:  # noqa: ARG002
            if self.dragging:
                cur = WinForms.Cursor.Position
                dx = cur.X - self.drag_start_mouse.X
                dy = cur.Y - self.drag_start_mouse.Y
                if abs(dx) > 4 or abs(dy) > 4:
                    self.moved = True
                if self.moved:
                    self.Location = Drawing.Point(self.drag_start_loc.X + dx, self.drag_start_loc.Y + dy)
                return

            new_bub = self._hit_bubble(e.X, e.Y)
            new_orb = self._hit_orb(e.X, e.Y) if new_bub is None else False
            if new_bub != self.hovered_key or new_orb != self.orb_hovered:
                self.hovered_key = new_bub
                self.orb_hovered = new_orb
                self.Cursor = WinForms.Cursors.Hand if (new_bub or new_orb) else WinForms.Cursors.Default
                self.Invalidate()

        def _on_mouse_up(self, sender, e) -> None:  # noqa: ARG002
            if e.Button != WinForms.MouseButtons.Left:
                return
            if self.dragging:
                was_moved = self.moved
                self.dragging = False
                self.moved = False
                if not was_moved:
                    self.opened = not self.opened
                    self.hovered_key = None
                    self.Invalidate()
                return

            clicked = self._hit_bubble(e.X, e.Y)
            if clicked:
                self.opened = False
                self.hovered_key = None
                self.Invalidate()
                self._dispatch(clicked)

        def _on_mouse_leave(self, sender, args) -> None:  # noqa: ARG002
            if self.hovered_key is not None or self.orb_hovered:
                self.hovered_key = None
                self.orb_hovered = False
                self.Invalidate()

        def _dispatch(self, key: str) -> None:
            if api is None:
                return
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
                pass

        def _on_paint(self, sender, e) -> None:  # noqa: ARG002
            g = e.Graphics
            g.SmoothingMode = Drawing2D.SmoothingMode.AntiAlias
            g.InterpolationMode = Drawing2D.InterpolationMode.HighQualityBicubic
            g.Clear(TRANSPARENT_KEY)

            # Outer dashed rotating halo ring
            ring_r = RING_R + (4 if self.opened else 0)
            ring_alpha = 200 if (self.opened or self.orb_hovered) else int(115 + 55 * math.sin(self.pulse))
            ring_pen = Drawing.Pen(Drawing.Color.FromArgb(ring_alpha, 217, 138, 95), 1.6)
            ring_pen.DashStyle = Drawing2D.DashStyle.Dash
            state = g.Save()
            g.TranslateTransform(float(CENTER), float(CENTER))
            g.RotateTransform(-float(self.angle) * 0.7)
            g.DrawEllipse(ring_pen, float(-ring_r), float(-ring_r), float(ring_r * 2), float(ring_r * 2))
            g.Restore(state)
            ring_pen.Dispose()

            # Action bubbles when expanded
            if self.opened:
                glyphs = {
                    "chat": "💬",
                    "core": "✦",
                    "tasks": "✓",
                    "conn": "⛓",
                    "toggle": "◫",
                    "quit": "⏻",
                }
                for key, label, _tip, dx, dy in BUBBLES:
                    bx, by = CENTER + dx, CENTER + dy
                    is_hov = self.hovered_key == key
                    is_quit = key == "quit"
                    fill = BG_HOVER if is_hov else BG_DARK
                    border = (DANGER if is_quit else ACCENT_BRIGHT) if is_hov else Drawing.Color.FromArgb(145, 217, 138, 95)
                    fg = (DANGER if is_quit else ACCENT_BRIGHT) if is_hov else TEXT_LIGHT

                    b_brush = Drawing.SolidBrush(fill)
                    g.FillEllipse(b_brush, bx - BUBBLE_R, by - BUBBLE_R, BUBBLE_R * 2, BUBBLE_R * 2)
                    b_brush.Dispose()

                    b_pen = Drawing.Pen(border, 1.5 if is_hov else 1.1)
                    g.DrawEllipse(b_pen, bx - BUBBLE_R, by - BUBBLE_R, BUBBLE_R * 2, BUBBLE_R * 2)
                    b_pen.Dispose()

                    sf = Drawing.StringFormat()
                    sf.Alignment = Drawing.StringAlignment.Center
                    sf.LineAlignment = Drawing.StringAlignment.Center
                    t_brush = Drawing.SolidBrush(fg)
                    g.DrawString(glyphs.get(key, "•"), self.font_icon, t_brush, float(bx), float(by - 7), sf)
                    g.DrawString(label, self.font_label, t_brush, float(bx), float(by + 10), sf)
                    t_brush.Dispose()
                    sf.Dispose()

            # Center circular Orb clipped cleanly
            orb_r = ORB_R + (2 if (self.orb_hovered or self.opened) else 0)
            orb_rect = Drawing.RectangleF(float(CENTER - orb_r), float(CENTER - orb_r), float(orb_r * 2), float(orb_r * 2))
            clip_path = Drawing2D.GraphicsPath()
            clip_path.AddEllipse(orb_rect)
            st = g.Save()
            g.SetClip(clip_path)
            if orb_bmp is not None:
                g.TranslateTransform(float(CENTER), float(CENTER))
                g.RotateTransform(float(self.angle))
                g.DrawImage(orb_bmp, Drawing.RectangleF(float(-orb_r), float(-orb_r), float(orb_r * 2), float(orb_r * 2)))
            else:
                fb = Drawing.SolidBrush(Drawing.Color.FromArgb(201, 116, 72))
                g.FillEllipse(fb, orb_rect)
                fb.Dispose()
            g.Restore(st)
            clip_path.Dispose()

            orb_pen = Drawing.Pen(ACCENT_BRIGHT if (self.orb_hovered or self.opened) else ACCENT, 1.8)
            g.DrawEllipse(orb_pen, orb_rect)
            orb_pen.Dispose()

            # Hover tooltip pill at bottom when a bubble is hovered
            if self.opened and self.hovered_key:
                tip_text = next((t for k, _l, t, _x, _y in BUBBLES if k == self.hovered_key), "")
                if tip_text:
                    pill = Drawing.RectangleF(40.0, float(SIZE - 26), float(SIZE - 80), 22.0)
                    p_brush = Drawing.SolidBrush(BG_DARK)
                    g.FillRectangle(p_brush, pill)
                    p_brush.Dispose()
                    p_pen = Drawing.Pen(ACCENT, 1.0)
                    g.DrawRectangle(p_pen, pill.X, pill.Y, pill.Width, pill.Height)
                    p_pen.Dispose()
                    sf = Drawing.StringFormat()
                    sf.Alignment = Drawing.StringAlignment.Center
                    sf.LineAlignment = Drawing.StringAlignment.Center
                    t_brush = Drawing.SolidBrush(TEXT_LIGHT)
                    g.DrawString(tip_text, self.font_tip, t_brush, pill, sf)
                    t_brush.Dispose()
                    sf.Dispose()

        def close_orb(self) -> None:
            try:
                self.timer.Stop()
                self.Close()
                self.Dispose()
            except Exception:
                pass

    form = _OrbForm()
    form.Show()
    return {"form": form}
