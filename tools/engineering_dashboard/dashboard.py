"""
S.A.M. Engineering Console
===========================
A frameless, JARVIS-style desktop HUD over SAM's real engineering data:
subsystem health (data/reports/registry.json), benchmark trend history
(data/reports/benchmark_history.jsonl), and a live "RUN DIAGNOSTIC" button that
invokes the actual scripts/real_task_benchmark.py against ProgrammingCortex
-- the same 5-case suite from Cycle 3 -- and animates the plan/generate/
verify/apply pipeline stage by stage as real results come back.

Nothing here is a mockup: the subsystem list, the trend bars, and every
diagnostic run read/write the same data/reports/ files the CLI benchmark scripts
use. No benchmark logic is duplicated -- this file imports and calls
scripts/real_task_benchmark.py and scripts/benchmark_history.py directly.

Version note
------------
Pinned to flet==0.85.3 per request. This targets that version's current API:
`ft.run(main)` (not the older `ft.app(target=main)`), window settings under
`page.window.*`, and capitalized `ft.Colors` / `ft.Icons` / `ft.Border`. That
API was confirmed via web search at the time of writing (flet.dev / docs.
flet.dev, June 2026), since it postdates this assistant's training data --
but it was not possible to install Flet or open a display in the sandbox
this was authored in (no network, no GUI), so nothing below has been
visually verified end-to-end. See README.md in this folder for what to
check first if something errors on your machine.

Run:
    pip install -r requirements.txt
    python dashboard.py
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import flet as ft

# Locate the SAM repo and wire up the real scripts (no duplicated logic)
DASHBOARD_DIR = Path(__file__).resolve().parent
SAM_ROOT = DASHBOARD_DIR.parent.parent  # tools/engineering_dashboard -> repo root
SCRIPTS_DIR = SAM_ROOT / "scripts"
REPORTS_DIR = SAM_ROOT / "reports"

sys.path.insert(0, str(SCRIPTS_DIR))

_IMPORT_ERROR = None
try:
    import real_task_benchmark  # scripts/real_task_benchmark.py, built in Cycle 3
    import benchmark_history    # scripts/benchmark_history.py, built in Cycle 3
except Exception as exc:  # pragma: no cover - surfaced in the UI instead of crashing
    real_task_benchmark = None
    benchmark_history = None
    _IMPORT_ERROR = exc


# Palette / type tokens
class C:
    VOID = "#05070A"        # window backdrop
    PANEL = "#0A1018"       # panel fill
    PANEL_EDGE = "#132029"  # panel hairline
    CYAN = "#4FE3FF"        # primary HUD accent
    CYAN_DIM = "#1C4A57"    # inactive cyan (borders, dividers)
    CYAN_FAINT = "#0F2830"  # cyan fill for active states
    AMBER = "#FFB454"       # partial / warning
    RED = "#FF5C5C"         # failed / blocked
    GREEN = "#4CFFB0"       # pass / healthy
    TEXT = "#E6F6FA"
    TEXT_MUTED = "#5C7A87"


FONT = "Share Tech Mono"
FONT_FALLBACK = ["Consolas", "SF Mono", "DejaVu Sans Mono", "Courier New", "monospace"]
STAGE_NAMES = ["TARGET", "GENERATE", "VERIFY", "APPLY"]


def mono(value, size=12, color=C.TEXT, weight=None, spacing=0.0, expand=None):
    """Shorthand for a Text control in the console's house font."""
    return ft.Text(
        value, size=size, color=color, weight=weight,
        style=ft.TextStyle(letter_spacing=spacing),
        font_family=FONT, font_family_fallback=FONT_FALLBACK, expand=expand,
    )


# Data loading (reads the same files the CLI scripts write)
def load_registry() -> dict:
    try:
        return json.loads((REPORTS_DIR / "registry.json").read_text())
    except Exception:
        return {}


def load_history() -> list[dict]:
    if benchmark_history is not None:
        try:
            return benchmark_history.read_history()
        except Exception:
            pass
    path = REPORTS_DIR / "benchmark_history.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def health_color(state: str) -> str:
    return {
        "active": C.GREEN, "partial": C.AMBER,
        "phantom": C.RED, "inactive": C.TEXT_MUTED,
    }.get(state, C.TEXT_MUTED)


# Structural motif: a bracketed panel, reused for every section
def panel(title: str, content: ft.Control, width=None, expand=None) -> ft.Container:
    return ft.Container(
        width=width,
        expand=expand,
        bgcolor=C.PANEL,
        border=ft.Border.all(1, C.PANEL_EDGE),
        border_radius=4,
        padding=14,
        content=ft.Column(
            spacing=10,
            expand=True,
            controls=[
                ft.Row(spacing=4, controls=[
                    mono("\u27e6", size=13, color=C.CYAN),
                    mono(title, size=12, color=C.CYAN, weight=ft.FontWeight.BOLD, spacing=2),
                    mono("\u27e7", size=13, color=C.CYAN),
                ]),
                ft.Container(height=1, bgcolor=C.CYAN_DIM),
                content,
            ],
        ),
    )


# Left panel: subsystem health, straight from registry.json
def build_subsystem_list(registry: dict) -> ft.Control:
    rows = []
    for name, meta in sorted(registry.items()):
        state = meta.get("health_state", "unknown") if isinstance(meta, dict) else "unknown"
        rows.append(
            ft.Row(spacing=8, controls=[
                ft.Container(width=8, height=8, border_radius=4, bgcolor=health_color(state)),
                mono(name, size=12, expand=True),
                mono(state.upper(), size=10, color=C.TEXT_MUTED),
            ])
        )
    if not rows:
        rows = [mono("NO REGISTRY DATA", size=12, color=C.TEXT_MUTED)]
    return ft.ListView(controls=rows, spacing=7, expand=True)


# Right panel: benchmark trend, drawn as bars from real history (no
# external chart control -- see README for why)
def build_trend_bars(history: list[dict], benchmark: str, metric: str, label: str, color: str) -> ft.Control:
    points = [
        e["metrics"][metric] for e in history
        if e.get("benchmark") == benchmark and isinstance(e.get("metrics", {}).get(metric), (int, float))
    ][-12:]

    if not points:
        return ft.Column(spacing=2, controls=[
            mono(label, size=11, color=C.TEXT_MUTED),
            mono("no runs yet", size=10, color=C.TEXT_MUTED),
        ])

    bars = [
        ft.Container(width=10, height=max(4, int(v * 60)), bgcolor=color, border_radius=1)
        for v in points
    ]
    return ft.Column(spacing=4, controls=[
        ft.Row(controls=[
            mono(label, size=11, color=C.TEXT_MUTED, expand=True),
            mono(f"{points[-1]:.0%}", size=13, color=color, weight=ft.FontWeight.BOLD),
        ]),
        ft.Row(bars, spacing=3, vertical_alignment=ft.CrossAxisAlignment.END, height=64),
    ])


# Center panel: the live engineering loop
class LoopView:
    """Owns the stage tracker + log + the background thread that drives them.

    Clicking RUN calls the real `real_task_benchmark.run()` -- the same
    5-case suite the CLI uses -- then reveals each case's already-real
    result stage by stage. The pacing (time.sleep between stages) is purely
    for legibility: the benchmark itself finishes in milliseconds, and every
    number shown is the genuine result, not simulated.
    """

    def __init__(self, page: ft.Page):
        self.page = page
        self.stage_boxes = [self._make_stage_box(s) for s in STAGE_NAMES]
        self.stage_row = ft.Row(self.stage_boxes, spacing=14)
        self.status_dot = ft.Container(width=14, height=14, border_radius=7, bgcolor=C.CYAN_DIM,
                                        border=ft.Border.all(2, C.CYAN_DIM))
        self.current_case_text = mono("IDLE", size=12, color=C.TEXT_MUTED)
        self.log = ft.ListView(controls=[], spacing=3, expand=True, auto_scroll=True)
        self.run_button = ft.ElevatedButton(
            content="RUN DIAGNOSTIC",
            icon=ft.Icons.PLAY_ARROW,
            on_click=self.run_diagnostic,
            bgcolor=C.CYAN_FAINT,
            color=C.CYAN,
        )
        if real_task_benchmark is None:
            self._log(f"real_task_benchmark import failed: {_IMPORT_ERROR}")
            self.run_button.disabled = True

    @staticmethod
    def _make_stage_box(label: str) -> ft.Container:
        return ft.Container(
            width=100, height=42, border=ft.Border.all(1, C.CYAN_DIM), border_radius=3,
            content=ft.Row([mono(label, size=10, color=C.TEXT_MUTED, spacing=1)],
                            alignment=ft.MainAxisAlignment.CENTER),
        )

    @staticmethod
    def _stage_color(state: str) -> str:
        return {"pending": C.CYAN_DIM, "active": C.CYAN, "pass": C.GREEN, "fail": C.RED}[state]

    def _set_stage(self, index: int, state: str):
        box = self.stage_boxes[index]
        color = self._stage_color(state)
        box.border = ft.Border.all(2 if state != "pending" else 1, color)
        box.bgcolor = C.CYAN_FAINT if state == "active" else None
        box.content.controls[0].color = color if state != "pending" else C.TEXT_MUTED

    def _reset_stages(self):
        for i in range(len(self.stage_boxes)):
            self._set_stage(i, "pending")

    def _log(self, line: str):
        ts = time.strftime("%H:%M:%S")
        self.log.controls.append(mono(f"[{ts}] {line}", size=11))
        if len(self.log.controls) > 300:
            self.log.controls.pop(0)
        try:
            self.page.update()
        except Exception:
            pass

    def run_diagnostic(self, e=None):
        if real_task_benchmark is None:
            return
        self.run_button.disabled = True
        self.status_dot.bgcolor = C.CYAN
        self.page.update()
        threading.Thread(target=self._run_worker, daemon=True).start()

    def _run_worker(self):
        self._log("── diagnostic run started (5 real cases via ProgrammingCortex) ──")
        report = real_task_benchmark.run()

        for case in report["results"]:
            self.current_case_text.value = case["case_id"]
            self._reset_stages()
            self.page.update()
            time.sleep(0.3)

            self._set_stage(0, "active")
            self.page.update()
            time.sleep(0.25)
            self._set_stage(0, "pass" if case["planning_correct"] else "fail")

            gen_ok = case["backend"] not in ("null_template", "none", "crash")
            self._set_stage(1, "active")
            self.page.update()
            time.sleep(0.25)
            self._set_stage(1, "pass" if gen_ok else "fail")

            verify_apply_state = "pass" if case["task_completed"] else ("fail" if gen_ok else "pending")
            self._set_stage(2, verify_apply_state)
            self._set_stage(3, verify_apply_state)
            self.page.update()
            time.sleep(0.2)

            status = "COMPLETE" if case["task_completed"] else "BLOCKED"
            self._log(
                f"{case['case_id']:<32} plan={'OK' if case['planning_correct'] else 'FAIL':<4} "
                f"backend={case['backend']:<14} {status}"
                + (f"  ({case['detail']})" if case["detail"] else "")
            )

        self._log(
            f"── done: planning {report['planning_accuracy']:.0%} · "
            f"completion {report['task_completion_rate']:.0%} · "
            f"{report['cases_blocked_by_null_backend']}/{report['total']} blocked on null backend ──"
        )

        if benchmark_history is not None:
            try:
                benchmark_history.record("real_task_benchmark", {
                    "total": report["total"],
                    "planning_accuracy": report["planning_accuracy"],
                    "task_completion_rate": report["task_completion_rate"],
                    "cases_blocked_by_null_backend": report["cases_blocked_by_null_backend"],
                }, note="run from engineering dashboard")
            except Exception:
                pass

        self.current_case_text.value = "IDLE"
        self.status_dot.bgcolor = C.CYAN_DIM
        self.run_button.disabled = False
        self.page.update()


def build_center(loop: LoopView) -> ft.Control:
    return ft.Column(
        expand=True,
        spacing=10,
        controls=[
            loop.stage_row,
            loop.run_button,
            ft.Container(
                expand=True,
                bgcolor=C.VOID,
                border=ft.Border.all(1, C.CYAN_FAINT),
                border_radius=3,
                padding=8,
                content=loop.log,
            ),
        ],
    )


def build_header(loop: LoopView, on_close) -> ft.Control:
    return ft.Container(
        bgcolor=C.PANEL,
        padding=12,
        content=ft.WindowDragArea(
            expand=True,
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                controls=[
                    ft.Row(spacing=10, controls=[
                        loop.status_dot,
                        mono("S.A.M.", size=20, color=C.TEXT, weight=ft.FontWeight.BOLD, spacing=4),
                        mono("ENGINEERING CONSOLE", size=11, color=C.TEXT_MUTED, spacing=2),
                    ]),
                    ft.Row(spacing=14, controls=[
                        loop.current_case_text,
                        ft.IconButton(ft.Icons.CLOSE, icon_color=C.TEXT_MUTED, on_click=on_close),
                    ]),
                ],
            ),
        ),
    )


def main(page: ft.Page):
    page.title = "S.A.M. -- Engineering Console"
    page.bgcolor = C.VOID
    page.padding = 0
    page.window.width = 1180
    page.window.height = 760
    page.window.bgcolor = C.VOID
    page.window.title_bar_hidden = True
    page.window.title_bar_buttons_hidden = True
    page.window.frameless = True
    page.window.shadow = True
    page.theme = ft.Theme(font_family=FONT)
    try:
        page.fonts = {
            FONT: "https://raw.githubusercontent.com/google/fonts/main/ofl/sharetechmono/ShareTechMono-Regular.ttf",
        }
    except Exception:
        pass  # falls back to FONT_FALLBACK / system monospace, see module docstring

    registry = load_registry()
    history = load_history()
    loop = LoopView(page)

    async def handle_close(e):
        await page.window.close()

    left = panel("SUBSYSTEMS", build_subsystem_list(registry), width=250)
    center = panel("ENGINEERING LOOP -- LIVE", build_center(loop), expand=True)
    right = panel(
        "BENCHMARK TREND",
        ft.Column(spacing=16, controls=[
            build_trend_bars(history, "engineering_benchmark", "routing_accuracy", "ROUTING", C.CYAN),
            build_trend_bars(history, "real_task_benchmark", "planning_accuracy", "PLANNING", C.GREEN),
            build_trend_bars(history, "real_task_benchmark", "task_completion_rate", "COMPLETION", C.AMBER),
        ]),
        width=230,
    )

    page.add(
        ft.Column(
            expand=True,
            spacing=0,
            controls=[
                build_header(loop, handle_close),
                ft.Container(
                    expand=True,
                    padding=14,
                    content=ft.Row([left, center, right], expand=True, spacing=10),
                ),
            ],
        )
    )


if __name__ == "__main__":
    ft.run(main)
