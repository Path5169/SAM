"""hub.flet_dashboard

Native Flet 0.85.3 hub dashboard window.

Run with:  python tools/ui/main_hub.py
Opens a native desktop window showing all connected spokes with tabs
for: Feed, OS Stats, Files, Screen.

The hub WebSocket server runs in a background asyncio thread.
The Flet UI runs on the main thread and receives updates via a queue.
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time

import flet as ft

from .authority  import get_or_create_master_key
from .models     import HubCommand, make_frame
from .registry   import SpokeRegistry
from .server     import serve_spokes

log = logging.getLogger("hub.flet_dashboard")

# Colours
BG     = "#080c10"
PANEL  = "#0d1520"
BORDER = "#1a2a3a"
ACCENT = "#00aaff"
DIM    = "#4a6a8a"
FG     = "#c8d8e8"
GREEN  = "#00ff88"
RED    = "#ff4444"
AMBER  = "#ffaa00"

# Width of the sidebar in pixels: used for proportional bar calculations.
_SIDEBAR_W = 260
_BAR_INNER_W = _SIDEBAR_W - 48   # account for padding


def _bar(pct: float, color: str = ACCENT, height: int = 4) -> ft.Container:
    """Proportional fill bar.  pct is 0-100.
    Uses explicit pixel widths because ft.Container.expand only accepts int."""
    filled_w = max(0, min(int(_BAR_INNER_W * pct / 100), _BAR_INNER_W))
    return ft.Container(
        bgcolor=BORDER,
        border_radius=2,
        height=height,
        clip_behavior=ft.ClipBehavior.HARD_EDGE,
        content=ft.Container(
            bgcolor=color,
            width=filled_w,
            border_radius=2,
        ),
    )


def _label(text: str, size: int = 10, color: str = DIM, **kw) -> ft.Text:
    return ft.Text(text, size=size, color=color,
                   font_family="Courier New", **kw)


def _btn(label: str, on_click, color: str = DIM) -> ft.OutlinedButton:
    return ft.OutlinedButton(
        label,
        on_click=on_click,
        style=ft.ButtonStyle(
            color=color,
            side=ft.BorderSide(1, color),
            shape=ft.RoundedRectangleBorder(radius=0),
            text_style=ft.TextStyle(font_family="Courier New", size=11),
            padding=ft.Padding.symmetric(horizontal=12, vertical=5),
        ),
    )


# Main dashboard app

class HubDashboard:
    def __init__(self, registry: SpokeRegistry, master_key: str):
        self._reg        = registry
        self._key        = master_key
        self._event_q: queue.Queue = queue.Queue()
        self._selected: str | None = None

        # Per-spoke state
        self._feeds:   dict[str, list[dict]] = {}
        self._os:      dict[str, dict]       = {}
        self._files:   dict[str, dict]       = {}
        self._content: dict[str, dict]       = {}
        self._frames:  dict[str, str]        = {}   # base64 JPEG

        # UI refs (set during build)
        self._page: ft.Page | None = None
        self._node_list_col: ft.Column | None = None
        self._detail_col:    ft.Column | None = None
        self._tab_bar:       ft.Row | None    = None
        self._current_tab   = "feed"
        self._file_path_tf: ft.TextField | None = None

        # Ref for the sidebar status line ("Waiting for nodes..." / node count).
        # Stored on self so _render_node_list can update it via ref.current.
        self._status_ref: ft.Ref[ft.Text] = ft.Ref[ft.Text]()

    # Registry listener → queue

    def _on_event(self, event: dict) -> None:
        self._event_q.put(event)

    # Flet entry point

    def build(self, page: ft.Page) -> None:
        self._page = page
        page.title      = "SAM Hub"
        page.bgcolor    = BG
        page.padding    = 0
        page.fonts      = {"Courier New": "Courier New"}
        page.theme_mode = ft.ThemeMode.DARK

        # Sidebar
        self._node_list_col = ft.Column(
            scroll=ft.ScrollMode.AUTO, spacing=0, expand=True)

        sidebar = ft.Container(
            width=_SIDEBAR_W,
            bgcolor=PANEL,
            border=ft.Border.only(right=ft.BorderSide(1, BORDER)),
            content=ft.Column([
                ft.Container(
                    padding=ft.Padding.all(14),
                    border=ft.Border.only(bottom=ft.BorderSide(1, BORDER)),
                    content=ft.Column([
                        ft.Text("SAM HUB", size=16, color=ACCENT,
                                font_family="Courier New", weight=ft.FontWeight.BOLD),
                        ft.Text("Waiting for nodes...", size=10, color=DIM,
                                font_family="Courier New",
                                ref=self._status_ref),
                    ], spacing=2),
                ),
                ft.Container(content=self._node_list_col, expand=True),
            ], spacing=0, expand=True),
        )

        # Detail pane
        self._tab_bar     = ft.Row(spacing=4)
        self._detail_col  = ft.Column(
            scroll=ft.ScrollMode.AUTO, spacing=8, expand=True)

        detail = ft.Container(
            expand=True,
            content=ft.Column([
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=14, vertical=10),
                    border=ft.Border.only(bottom=ft.BorderSide(1, BORDER)),
                    content=self._tab_bar,
                ),
                ft.Container(
                    content=self._detail_col, expand=True,
                    padding=ft.Padding.all(14),
                ),
            ], spacing=0, expand=True),
        )

        page.add(ft.Row([sidebar, detail], spacing=0, expand=True))
        self._render_empty()
        self._build_tab_bar()

        # Register listener and start polling
        self._reg.add_listener(self._on_event)
        page.run_task(self._poll_events)

    def _build_tab_bar(self):
        tabs = [("FEED","feed"), ("OS","os"), ("FILES","files"), ("SCREEN","screen")]
        self._tab_bar.controls.clear()
        for label, tid in tabs:
            active = tid == self._current_tab
            self._tab_bar.controls.append(
                ft.OutlinedButton(
                    label,
                    on_click=lambda e, t=tid: self._switch_tab(t),
                    style=ft.ButtonStyle(
                        color=ACCENT if active else DIM,
                        side=ft.BorderSide(1, ACCENT if active else BORDER),
                        shape=ft.RoundedRectangleBorder(radius=0),
                        text_style=ft.TextStyle(font_family="Courier New", size=11),
                        padding=ft.Padding.symmetric(horizontal=10, vertical=4),
                    ),
                )
            )

    def _switch_tab(self, tab: str):
        self._current_tab = tab
        self._build_tab_bar()
        self._render_detail()
        if self._page: self._page.update()

    # Event polling

    async def _poll_events(self):
        while True:
            await asyncio.sleep(0.1)
            dirty = False
            while not self._event_q.empty():
                try:
                    ev = self._event_q.get_nowait()
                    self._apply_event(ev)
                    dirty = True
                except queue.Empty:
                    break
            if dirty and self._page:
                self._render_node_list()
                self._render_detail()
                self._page.update()

    def _apply_event(self, ev: dict):
        t = ev.get("type"); p = ev.get("payload", {})
        if t == "spoke_list":
            pass  # handled by initial render
        elif t in ("spoke_joined", "spoke_updated"):
            pass  # registry already updated
        elif t == "spoke_left":
            sid = p.get("spoke_id")
            if sid == self._selected: self._selected = None
        elif t == "conversation_turn":
            sid = p.get("spoke_id","")
            self._feeds.setdefault(sid,[]).append(p)
            if len(self._feeds[sid]) > 200: self._feeds[sid].pop(0)
        elif t == "os_stats":
            self._os[p.get("spoke_id","")] = p
        elif t == "file_list":
            self._files[p.get("spoke_id","")] = p
        elif t == "file_content":
            self._content[p.get("spoke_id","")] = p
        elif t == "screen_frame":
            self._frames[p.get("spoke_id","")] = p.get("frame","")

    # Node list

    def _render_node_list(self):
        if self._node_list_col is None: return
        spokes = self._reg.all_spokes()
        self._node_list_col.controls.clear()

        # Update sidebar status line via stored Ref
        if self._status_ref.current is not None:
            n = len(spokes)
            self._status_ref.current.value = (
                "No nodes connected." if n == 0 else
                f"{n} node{'s' if n != 1 else ''} connected."
            )

        if not spokes:
            self._node_list_col.controls.append(
                ft.Container(padding=ft.Padding.all(14),
                             content=_label("No nodes connected.\n\nConfigure spokes with\nhub_key.txt + hub_url.txt",
                                            size=10)))
            return
        for s in spokes:
            age   = time.time() - s.last_seen
            live  = age < 15
            color = GREEN if live else DIM
            badge_txt = "LIVE" if live else "IDLE"
            selected = s.spoke_id == self._selected

            # CPU bar width in pixels (sidebar inner width minus card padding)
            card_inner_w = _SIDEBAR_W - 48
            cpu_filled   = max(0, min(int(card_inner_w * s.cpu_pct / 100), card_inner_w))

            card = ft.Container(
                padding=ft.Padding.all(12),
                bgcolor="#0d1a28" if selected else PANEL,
                border=ft.Border.only(
                    left=ft.BorderSide(2, ACCENT) if selected else ft.BorderSide(0, "transparent"),
                    bottom=ft.BorderSide(1, BORDER)),
                on_click=lambda e, sid=s.spoke_id: self._select_node(sid),
                content=ft.Column([
                    ft.Row([
                        ft.Text(s.nickname, size=13, color=FG,
                                font_family="Courier New", expand=True),
                        ft.Container(
                            content=ft.Text(badge_txt, size=9, color=color,
                                            font_family="Courier New"),
                            bgcolor="#001a33" if live else "#0a0a0a",
                            border=ft.Border.all(1, color),
                            padding=ft.Padding.symmetric(horizontal=5, vertical=1),
                        ),
                    ]),
                    _label(f"{s.platform} · SAM {s.sam_version}", size=10),
                    ft.Container(height=4),
                    ft.Row([
                        _label(f"CPU {s.cpu_pct:.0f}%"),
                        _label(f"RAM {s.ram_pct:.0f}%"),
                        _label(f"DISK {s.disk_pct:.0f}%"),
                    ], spacing=12),
                    ft.Container(
                        bgcolor=BORDER, border_radius=2, height=3,
                        clip_behavior=ft.ClipBehavior.HARD_EDGE,
                        content=ft.Container(
                            bgcolor=ACCENT,
                            width=cpu_filled,
                        ),
                    ),
                ], spacing=3),
            )
            self._node_list_col.controls.append(card)

    def _select_node(self, spoke_id: str):
        self._selected = spoke_id
        self._render_node_list()
        self._render_detail()
        if self._page: self._page.update()

    # Detail pane

    def _render_empty(self):
        if self._detail_col is None: return
        self._detail_col.controls = [
            ft.Container(
                expand=True,
                content=ft.Column([
                    _label("SELECT A NODE", size=12, color=DIM)
                ], alignment=ft.MainAxisAlignment.CENTER,
                   horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            )
        ]

    def _render_detail(self):
        if not self._selected:
            self._render_empty(); return
        tab = self._current_tab
        if tab == "feed":    self._render_feed()
        elif tab == "os":    self._render_os()
        elif tab == "files": self._render_files()
        elif tab == "screen":self._render_screen()

    # FEED tab

    def _render_feed(self):
        sid    = self._selected
        spoke  = self._reg.get_spoke(sid)
        turns  = self._feeds.get(sid, [])
        stream = spoke.streaming_feed if spoke else False

        def toggle_feed(e):
            cmd = HubCommand.START_FEED if not stream else HubCommand.STOP_FEED
            asyncio.run_coroutine_threadsafe(
                self._reg.send_to_spoke(sid, json.dumps(make_frame(cmd, {}))),
                self._get_loop())
            if spoke:
                spoke.streaming_feed = not stream
            self._render_detail()
            if self._page: self._page.update()

        turn_widgets = []
        for t in turns[-50:]:   # show last 50
            is_user = t.get("role") == "user"
            ts = time.strftime("%H:%M:%S", time.localtime(t.get("timestamp", 0)))
            turn_widgets.append(ft.Container(
                padding=ft.Padding.all(8),
                bgcolor="#0a1a2a" if is_user else "#0a180a",
                border=ft.Border.all(1, "#1a3a5a" if is_user else "#1a2a1a"),
                border_radius=2,
                content=ft.Column([
                    ft.Row([
                        _label("YOU" if is_user else "SAM", size=9,
                               color="#8ac8ff" if is_user else "#88cc88"),
                        _label(ts, size=9),
                    ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ft.Text(t.get("content",""), size=12, color=FG,
                            font_family="Courier New", selectable=True),
                ], spacing=4),
                margin=ft.Margin.only(bottom=6),
            ))

        self._detail_col.controls = [
            ft.Row([
                ft.Text(
                    "● LIVE FEED" if stream else f"Feed paused · {len(turns)} turns",
                    size=11,
                    color=GREEN if stream else DIM,
                    font_family="Courier New",
                    expand=True,
                ),
                _btn("STOP FEED" if stream else "START FEED", toggle_feed,
                     color=GREEN if stream else DIM),
            ]),
            ft.Divider(color=BORDER, height=1),
            ft.Column(turn_widgets, scroll=ft.ScrollMode.AUTO,
                      expand=True, spacing=0) if turn_widgets
            else _label("Start feed to see live conversation." if not stream
                        else "Waiting for conversation...", size=11),
        ]

    # OS tab

    def _render_os(self):
        sid   = self._selected
        stats = self._os.get(sid)

        def fetch(e):
            asyncio.run_coroutine_threadsafe(
                self._reg.send_to_spoke(sid, json.dumps(make_frame(HubCommand.GET_OS_STATS,{}))),
                self._get_loop())

        if not stats:
            self._detail_col.controls = [
                _label("No data yet.", size=11),
                ft.Container(height=8),
                _btn("FETCH OS STATS", fetch),
            ]
            return

        # Stat card bar width based on a fixed card content width (~180px at 3-up)
        _STAT_BAR_W = 160

        def stat_card(label, value, sub, pct, color):
            filled = max(0, min(int(_STAT_BAR_W * pct / 100), _STAT_BAR_W))
            return ft.Container(
                bgcolor=PANEL, border=ft.Border.all(1, BORDER),
                padding=ft.Padding.all(12), expand=True,
                content=ft.Column([
                    _label(label, size=9, color=DIM),
                    ft.Text(value, size=20, color=ACCENT, font_family="Courier New"),
                    _label(sub, size=9),
                    ft.Container(height=2),
                    ft.Container(
                        bgcolor=BORDER, border_radius=2, height=5,
                        clip_behavior=ft.ClipBehavior.HARD_EDGE,
                        content=ft.Container(bgcolor=color, width=filled),
                    ),
                ], spacing=2),
            )

        procs = stats.get("processes",[])
        proc_rows = [ft.DataRow(cells=[
            ft.DataCell(ft.Text(str(p["pid"]),size=10,font_family="Courier New",color=DIM)),
            ft.DataCell(ft.Text(p["name"],size=10,font_family="Courier New")),
            ft.DataCell(ft.Text(str(p["cpu"]),size=10,font_family="Courier New",
                                color="#ff8844" if p["cpu"]>20 else FG)),
            ft.DataCell(ft.Text(str(p["mem"]),size=10,font_family="Courier New")),
        ]) for p in procs]

        self._detail_col.controls = [
            ft.Row([_label(f"Host: {stats.get('hostname','')}  ·  {stats.get('platform','')}",
                           size=11, color=FG), ft.Container(expand=True),
                    _btn("REFRESH", fetch)]),
            ft.Container(height=8),
            ft.Row([
                stat_card("CPU", f"{stats.get('cpu_pct',0):.1f}%",
                          f"{stats.get('cpu_count',0)} cores", stats.get('cpu_pct',0), ACCENT),
                stat_card("MEMORY", f"{stats.get('ram_pct',0):.1f}%",
                          f"{stats.get('ram_used_gb',0)}GB / {stats.get('ram_total_gb',0)}GB",
                          stats.get('ram_pct',0), GREEN),
                stat_card("DISK", f"{stats.get('disk_pct',0):.1f}%",
                          f"{stats.get('disk_used_gb',0)}GB / {stats.get('disk_total_gb',0)}GB",
                          stats.get('disk_pct',0), AMBER),
            ], spacing=8),
            ft.Container(height=12),
            _label("TOP PROCESSES", size=10, color=DIM),
            ft.Container(height=4),
            ft.DataTable(
                columns=[
                    ft.DataColumn(ft.Text("PID",size=10,font_family="Courier New",color=DIM)),
                    ft.DataColumn(ft.Text("NAME",size=10,font_family="Courier New",color=DIM)),
                    ft.DataColumn(ft.Text("CPU%",size=10,font_family="Courier New",color=DIM)),
                    ft.DataColumn(ft.Text("MEM%",size=10,font_family="Courier New",color=DIM)),
                ],
                rows=proc_rows,
                border=ft.Border.all(1, BORDER),
                horizontal_lines=ft.BorderSide(1, "#0a1520"),
                column_spacing=20,
                heading_row_height=28,
                data_row_min_height=24,       # flet 0.85: data_row_height was replaced by min/max
                data_row_max_height=24,
            ) if proc_rows else _label("No process data.", size=10),
        ]

    # FILES tab

    def _render_files(self):
        sid     = self._selected
        fl      = self._files.get(sid)
        content = self._content.get(sid)

        if self._file_path_tf is None:
            self._file_path_tf = ft.TextField(
                hint_text="Path (blank = root)", bgcolor="#0d1a28",
                color=FG,
                hint_style=ft.TextStyle(color=DIM, font_family="Courier New"),
                text_style=ft.TextStyle(font_family="Courier New", size=11),
                border_color=BORDER, focused_border_color=ACCENT,
                height=36, content_padding=ft.Padding.symmetric(horizontal=8, vertical=6),
            )

        def go(e):
            path = self._file_path_tf.value or ""
            asyncio.run_coroutine_threadsafe(
                self._reg.send_to_spoke(sid, json.dumps(make_frame(HubCommand.LIST_FILES,{"path":path}))),
                self._get_loop())

        def open_entry(path: str, is_dir: bool):
            if is_dir:
                self._file_path_tf.value = path
                asyncio.run_coroutine_threadsafe(
                    self._reg.send_to_spoke(sid, json.dumps(make_frame(HubCommand.LIST_FILES,{"path":path}))),
                    self._get_loop())
            else:
                asyncio.run_coroutine_threadsafe(
                    self._reg.send_to_spoke(sid, json.dumps(make_frame(HubCommand.READ_FILE,{"path":path}))),
                    self._get_loop())

        entries_col = ft.Column(spacing=0, scroll=ft.ScrollMode.AUTO)

        if fl:
            if fl.get("parent") is not None:
                entries_col.controls.append(ft.Container(
                    padding=ft.Padding.symmetric(horizontal=12, vertical=6),
                    border=ft.Border.only(bottom=ft.BorderSide(1,"#0a1520")),
                    on_click=lambda e, p=fl["parent"]: open_entry(p, True),
                    content=ft.Row([
                        _label("↑", size=12, color=ACCENT),
                        _label("..", size=11, color=ACCENT),
                    ], spacing=8),
                ))
            for entry in fl.get("entries",[]):
                icon  = "📁" if entry["is_dir"] else "📄"
                color = "#88bbff" if entry["is_dir"] else FG
                size  = entry.get("size")
                size_str = "" if size is None else (
                    f"{size}B" if size<1024 else f"{size//1024}KB" if size<1024*1024 else f"{size//1024//1024}MB")
                entries_col.controls.append(ft.Container(
                    padding=ft.Padding.symmetric(horizontal=12,vertical=5),
                    border=ft.Border.only(bottom=ft.BorderSide(1,"#0a1520")),
                    on_click=lambda e,p=entry["path"],d=entry["is_dir"]: open_entry(p,d),
                    content=ft.Row([
                        ft.Text(icon, size=12),
                        ft.Text(entry["name"], size=11, color=color,
                                font_family="Courier New", expand=True),
                        _label(size_str, size=10),
                    ], spacing=8),
                ))

        content_view = ft.Container(expand=True)
        if content and content.get("spoke_id") == sid:
            body = content.get("content","")
            if content.get("is_binary"): body = f"[Binary: base64]\n{body[:400]}..."
            content_view = ft.Container(
                expand=True, bgcolor="#050810",
                border=ft.Border.all(1,BORDER),
                padding=ft.Padding.all(10),
                content=ft.Column([
                    ft.Row([
                        _label(content.get("path",""), size=10, expand=True),
                        _label(f"{'TRUNCATED ' if content.get('truncated') else ''}{content.get('size',0)} bytes", size=10),
                    ]),
                    ft.Container(height=6),
                    ft.Text(body, size=10, color="#aaccaa",
                            font_family="Courier New", selectable=True),
                ], scroll=ft.ScrollMode.AUTO),
            )

        self._detail_col.controls = [
            ft.Row([
                ft.Container(content=self._file_path_tf, expand=True),
                _btn("GO", go),
            ], spacing=8),
            ft.Container(height=6),
            ft.Row([
                ft.Container(
                    width=300,
                    border=ft.Border.all(1,BORDER),
                    content=entries_col,
                    expand=False,
                ),
                content_view,
            ], spacing=8, vertical_alignment=ft.CrossAxisAlignment.START, expand=True),
        ]

    # SCREEN tab

    def _render_screen(self):
        sid   = self._selected
        spoke = self._reg.get_spoke(sid)
        frame = self._frames.get(sid)
        stream = spoke.streaming_screen if spoke else False

        def toggle(e):
            cmd = HubCommand.START_SCREEN if not stream else HubCommand.STOP_SCREEN
            asyncio.run_coroutine_threadsafe(
                self._reg.send_to_spoke(sid, json.dumps(make_frame(cmd,{}))),
                self._get_loop())
            if spoke: spoke.streaming_screen = not stream
            self._render_detail()
            if self._page: self._page.update()

        img_widget = (
            ft.Image(src=frame, expand=True, fit=ft.BoxFit.CONTAIN)
            if frame else
            _label("WAITING FOR FRAME..." if stream else "START CAPTURE TO VIEW SCREEN",
                   size=11, color=DIM)
        )

        self._detail_col.controls = [
            ft.Row([
                ft.Text("● SCREEN LIVE" if stream else "Screen paused · ~2fps JPEG",
                        size=11, color=GREEN if stream else DIM,
                        font_family="Courier New", expand=True),
                _btn("STOP" if stream else "START CAPTURE", toggle,
                     color=GREEN if stream else DIM),
            ]),
            ft.Divider(color=BORDER, height=1),
            ft.Container(
                expand=True, bgcolor="#050810",
                content=ft.Column([img_widget],
                                   alignment=ft.MainAxisAlignment.CENTER,
                                   horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                                   expand=True),
            ),
        ]

    # Asyncio loop reference

    _loop: asyncio.AbstractEventLoop | None = None

    def _get_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            self._loop = asyncio.get_event_loop()
        return self._loop

    def set_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop


# Entry point

def run_hub():
    """Start hub server in background thread, open Flet dashboard."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    )

    master_key = get_or_create_master_key()
    from .storage import HubPersistence
    registry   = SpokeRegistry(persistence=HubPersistence())
    registry.load_from_persistence()  # repopulate spoke info + feeds from a prior run, if any
    dashboard  = HubDashboard(registry, master_key)

    # Start WebSocket server in a background thread with its own event loop
    loop = asyncio.new_event_loop()
    dashboard.set_loop(loop)

    def _run_server():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(serve_spokes(registry, master_key))

    t = threading.Thread(target=_run_server, name="hub-ws-server", daemon=True)
    t.start()

    print("\n" + "="*56)
    print("  SAM Hub")
    print("  Spoke gateway : ws://0.0.0.0:8766")
    print("  Master key    : data/hub_master.key")
    print("="*56 + "\n")

    ft.app(dashboard.build)   # positional: target= keyword removed in flet 0.21+
