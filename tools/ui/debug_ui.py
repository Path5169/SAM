"""Flet desktop client for conversation and runtime diagnostics.

Run with ``python tools/ui/debug_ui.py`` after starting the SAM backend.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the SAM root is on sys.path so `hub` resolves regardless of the
# working directory or launcher (this file lives in tools/ui/, so Python
# otherwise only puts tools/ui/ on the path). Mirrors sam.py.
_SAM_ROOT = Path(__file__).resolve().parents[2]
if str(_SAM_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAM_ROOT))

import asyncio
import base64
import io
import json
import re
import logging
import os
import time
from datetime import datetime
from typing import Any, Optional

import flet as ft
import websockets

from hub.authority import get_or_create_master_key, make_auth_token


def _play_local_audio(audio_bytes: bytes, mime_type: str | None) -> None:
    """Play one voice reply on the control deck's own speaker."""
    import pygame

    if not pygame.mixer.get_init():
        pygame.mixer.init()
    hint = "wav" if mime_type == "audio/wav" else "mp3" if mime_type == "audio/mpeg" else None
    audio = io.BytesIO(audio_bytes)
    if hint:
        pygame.mixer.music.load(audio, hint)
    else:
        pygame.mixer.music.load(audio)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.wait(50)

DEBUG_UI_BUILD = "2026-09-24.2-workspace"
CANDIDATE_HOSTS = ["127.0.0.1", "localhost", "[::1]"]
SAM_PORT = int(os.getenv("SAM_PORT", "8899"))

# UI Pro Max-derived direction: OLED dark mode, restrained green operational
# accent, high contrast, monospace for telemetry, sans-serif for hierarchy.
BG = "#0A0D12"
SURFACE = "#10151D"
SURFACE_2 = "#151C26"
SURFACE_3 = "#1A2330"
BORDER = "#263241"
TEXT = "#E7EDF5"
TEXT_DIM = "#8996A8"
MINT = "#35D6A3"
BLUE = "#6F9CFF"
AMBER = "#F2BE5C"
RED = "#F06B72"
CYAN = "#58C7E8"
PURPLE = "#A98CFF"


def txt(value: Any, size: int = 12, color: str = TEXT, mono: bool = False, **kw) -> ft.Text:
    return ft.Text(str(value), size=size, color=color,
                   font_family="JetBrains Mono" if mono else "IBM Plex Sans", **kw)


def label(value: Any, size: int = 10, color: str = TEXT_DIM, **kw) -> ft.Text:
    return txt(value, size=size, color=color, mono=True, **kw)


def safe(v: Any, default: str = "-") -> str:
    if v is None or v == "":
        return default
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def pct(v: Any) -> float:
    try:
        return max(0.0, min(100.0, float(v)))
    except Exception:
        return 0.0


def status_color(status: str) -> str:
    return {"healthy": MINT, "degraded": AMBER, "unhealthy": RED,
            "running": MINT, "active": MINT, "enabled": MINT,
            "disabled": TEXT_DIM, "unknown": TEXT_DIM}.get(str(status).lower(), TEXT_DIM)


def card(content: ft.Control, *, padding: int = 14, expand: bool = False) -> ft.Container:
    return ft.Container(content=content, bgcolor=SURFACE, border=ft.Border.all(1, BORDER),
                        border_radius=10, padding=padding, expand=expand)


def section_title(title: str, subtitle: str = "") -> ft.Column:
    controls = [txt(title.upper(), 12, TEXT, mono=True, weight=ft.FontWeight.W_600)]
    if subtitle:
        controls.append(label(subtitle, 10))
    return ft.Column(controls, spacing=2)


async def main(page: ft.Page) -> None:
    page.title = "SAM"
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = BG
    page.padding = 0
    page.window.width = 1440
    page.window.height = 900
    page.window.min_width = 1050
    page.window.min_height = 680
    page.window.resizable = True
    page.theme = ft.Theme(font_family="IBM Plex Sans")

    ws: Optional[Any] = None
    session_id: Optional[str] = None
    connected_url = ""
    current_view = "chat"
    advanced_open = False
    snapshot: dict[str, Any] = {}
    event_records: list[tuple[str, dict, float]] = []
    message_containers: dict[str, ft.Container] = {}
    model_rows: list[dict] = []
    chat_model: dict = {}
    chat_model_error: str | None = None
    ollama_error: str | None = None
    model_operation = ""
    show_all_models = False
    last_image_result: dict = {}
    last_speech_result: dict = {}
    last_transcription_result: dict = {}
    plugin_rows: list[dict] = []
    skill_rows: list[dict] = []
    selected_chat_file: str | None = None
    file_picker = ft.FilePicker()
    page.services.append(file_picker)
    capability_rows: list[dict] = []
    capability_install_status = label("", 10, BLUE)
    chat_messages: list[dict] = []
    event_filter = ""
    show_all_events = False
    auto_scroll_events = True
    mic_enabled = False
    screen_enabled = False
    pending_screen_click = ""

    # UI references
    nav_col = ft.Column(spacing=2, scroll=ft.ScrollMode.AUTO, expand=True)
    content_col = ft.Column(spacing=12, scroll=ft.ScrollMode.AUTO, expand=True)
    page_title = txt("SAM", 18, TEXT, weight=ft.FontWeight.W_600)
    page_subtitle = label("Your assistant", 10)
    conn_dot = ft.Container(width=8, height=8, border_radius=4, bgcolor=RED)
    conn_text = label("DISCONNECTED", 10, RED)
    health_text = label("HEALTH -", 10)
    health_badge = ft.Container(content=health_text, padding=ft.Padding.symmetric(horizontal=10, vertical=7),
                                bgcolor=SURFACE_2, border_radius=6, visible=False)
    component_text = label("0 COMPONENTS", 10)
    event_count_text = label("0 EVENTS", 10)
    ecosystem_text = label("0 CAP", 10)
    chat_list = ft.ListView(spacing=8, auto_scroll=True, expand=True, padding=4)
    event_list = ft.ListView(spacing=4, auto_scroll=True, expand=True, padding=4)
    input_field = ft.TextField(hint_text="Talk to SAM or enter a runtime command…",
                               bgcolor=SURFACE_2, border_color=BORDER,
                               focused_border_color=MINT, color=TEXT, multiline=True,
                               shift_enter=True,
                               min_lines=1, max_lines=5, expand=True,
                               text_style=ft.TextStyle(font_family="IBM Plex Sans", size=13),
                               hint_style=ft.TextStyle(color=TEXT_DIM))
    search_field = ft.TextField(hint_text="Filter events…", bgcolor=SURFACE_2,
                                border_color=BORDER, focused_border_color=BLUE,
                                color=TEXT, dense=True, height=38,
                                text_style=ft.TextStyle(font_family="JetBrains Mono", size=11))
    model_search = ft.TextField(hint_text="Search models by name or capability…",
                                bgcolor=SURFACE_2, border_color=BORDER, color=TEXT,
                                focused_border_color=MINT, dense=True, height=44, expand=True)
    capability_url_field = ft.TextField(hint_text="GitHub repository URL…", bgcolor=SURFACE_2, border_color=BORDER, focused_border_color=BLUE, color=TEXT, dense=True, height=38, expand=True)
    skill_zip_field = ft.TextField(hint_text="Skill ZIP path or public GitHub repo URL…", bgcolor=SURFACE_2, border_color=BORDER, focused_border_color=MINT, color=TEXT, dense=True, height=38, expand=True)
    voice_status = txt("Voice: connecting…", 11, TEXT_DIM)
    voice_heard = txt("Microphone transcript will appear here", 11, TEXT_DIM, selectable=True)
    voice_activity = txt("Waiting for speech", 11, TEXT_DIM)
    voice_backend = txt("Offline voice: checking…", 11, TEXT_DIM)
    microphone_button = ft.OutlinedButton("MIC CHECKING…", disabled=True,
                                          on_click=lambda e: send_json({"type": "microphone_set_enabled",
                                                                         "payload": {"enabled": not mic_enabled}}))
    screen_status = txt("Screen awareness: off", 11, TEXT_DIM)
    screen_button = ft.OutlinedButton("SCREEN OFF · TURN ON",
                                      on_click=lambda e: send_json({"type": "screen_set_enabled",
                                                                     "payload": {"enabled": not screen_enabled}}))
    vision_button = ft.OutlinedButton("WHAT'S ON MY SCREEN?",
                                      on_click=lambda e: send_json({"type": "send_message",
                                                                     "payload": {"text": "What is on my screen?"}}))
    confirm_screen_button = ft.OutlinedButton("CONFIRM CLICK", visible=False,
        on_click=lambda e: send_json({"type": "send_message",
            "payload": {"text": "/screen confirm " + pending_screen_click}}))
    cancel_screen_button = ft.TextButton("CANCEL", visible=False,
        on_click=lambda e: send_json({"type": "send_message",
            "payload": {"text": "/screen cancel"}}))
    # Flet 0.85.3 requires `src` even for an image that is initially hidden.
    screen_target_preview = ft.Image(src="", width=640, fit=ft.BoxFit.CONTAIN, visible=False)
    file_activity_title = txt("", 11, TEXT, weight=ft.FontWeight.W_600)
    file_activity_detail = txt("", 10, TEXT_DIM, selectable=True)
    file_activity_panel = card(ft.Column([file_activity_title, file_activity_detail], spacing=4))
    file_activity_panel.visible = False
    approval_title = txt("Permission required", 12, TEXT, weight=ft.FontWeight.W_600)
    approval_detail = label("", 10, TEXT_DIM, selectable=True)
    approval_card = card(ft.Column([
        ft.Row([ft.Icon(ft.Icons.SECURITY_ROUNDED, color="#F0C674", size=16), approval_title], spacing=6),
        approval_detail,
        ft.Row([
            ft.OutlinedButton("CANCEL", on_click=lambda e: approve_or_cancel("no")),
            ft.FilledButton("ALLOW FOR THIS TASK", on_click=lambda e: approve_or_cancel("yes")),
            ft.TextButton("ALWAYS ALLOW THIS SESSION", on_click=lambda e: approve_or_cancel("always")),
        ], alignment=ft.MainAxisAlignment.END, spacing=8),
    ], spacing=7))
    approval_card.visible = False

    def approve_or_cancel(answer: str):
        approval_card.visible = False
        update_page()
        send_json({"type": "send_message", "payload": {"text": answer}})
    working_expanded = True
    working_rows: dict[str, ft.Container] = {}
    working_title = txt("Working…", 11, TEXT, weight=ft.FontWeight.W_600)
    working_elapsed = label("", 9, TEXT_DIM)
    working_list = ft.Column(spacing=3)
    working_body = ft.Container(content=working_list, visible=True)
    working_toggle = ft.TextButton("HIDE", on_click=lambda e: toggle_working(),
                                   style=ft.ButtonStyle(color=TEXT_DIM))
    working_panel = card(ft.Column([
        ft.Row([ft.Row([ft.Icon(ft.Icons.AUTO_AWESOME_ROUNDED, size=14, color=CYAN), working_title], spacing=6),
                ft.Row([working_elapsed, working_toggle], spacing=4)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
        working_body,
    ], spacing=6))
    working_panel.visible = False

    def update_page():
        page.update()

    def set_connection(connected: bool, message: str):
        conn_dot.bgcolor = MINT if connected else RED
        conn_text.value = message.upper()
        conn_text.color = MINT if connected else RED

    def toggle_working():
        nonlocal working_expanded
        working_expanded = not working_expanded
        working_body.visible = working_expanded
        working_toggle.text = "HIDE" if working_expanded else "SHOW"
        update_page()

    def begin_working():
        nonlocal working_expanded
        working_rows.clear()
        working_list.controls.clear()
        working_title.value = "Working…"
        working_elapsed.value = ""
        working_expanded = True
        working_body.visible = True
        working_toggle.text = "HIDE"
        working_panel.visible = True

    def add_working_row(key: str, title: str, status: str = "running", detail: str = "", elapsed: str = ""):
        mark = "✓" if status == "success" else "!" if status == "failed" else "·"
        color = MINT if status == "success" else RED if status == "failed" else CYAN
        row = ft.Container(
            content=ft.Row([
                txt(mark, 11, color, mono=True, width=16),
                txt(title, 10, TEXT),
                label(detail[:120], 9, TEXT_DIM, expand=True),
                label(elapsed, 9, TEXT_DIM),
            ], spacing=5), padding=ft.Padding.symmetric(vertical=2),
        )
        existing = working_rows.get(key)
        if existing is None:
            working_rows[key] = row
            working_list.controls.append(row)
        else:
            index = working_list.controls.index(existing)
            working_rows[key] = row
            working_list.controls[index] = row

    def update_working(payload: dict):
        event_type = payload.get("type")
        if event_type == "task_started":
            begin_working()
            return
        if event_type == "task_step_started":
            key = f"step:{payload.get('iteration', 0)}:{payload.get('step', 0)}"
            add_working_row(key, str(payload.get("title") or "Running action"))
            working_title.value = "Working…"
        elif event_type == "task_step_completed":
            key = f"step:{payload.get('iteration', 0)}:{payload.get('step', 0)}"
            add_working_row(key, str(payload.get("title") or "Action"),
                            str(payload.get("status", "success")),
                            str(payload.get("detail", "")),
                            f"{payload.get('elapsed_ms', 0)} ms")
            working_elapsed.value = f"{payload.get('elapsed_ms', 0)} ms"
        elif event_type == "task_phase":
            key = f"phase:{len(working_rows)}"
            add_working_row(key, str(payload.get("detail") or payload.get("phase") or "Working"))
        elif event_type == "task_replanning":
            add_working_row(f"phase:{len(working_rows)}", "Adjusting the plan")

    def send_json(payload: dict):
        connection = ws
        if connection is None:
            return False

        async def send_safely():
            try:
                await connection.send(json.dumps(payload))
            except websockets.exceptions.ConnectionClosed:
                # connect_loop will announce the disconnect and reconnect.
                pass
            except Exception as exc:
                await log_event("error", {"detail": f"send failed: {exc}"})

        asyncio.create_task(send_safely())
        return True

    def show_approval_popup(payload: dict):
        """Show an explicit approval dialog for a structured pending action."""
        dialog = ft.AlertDialog(
            modal=True,
            title=txt(str(payload.get("title") or "SAM requests permission"), 16, TEXT,
                      weight=ft.FontWeight.W_600),
            content=ft.Column([
                txt(str(payload.get("detail") or "SAM wants to perform a protected action."),
                    12, TEXT, selectable=True),
                label("No action has been executed yet.", 10, TEXT_DIM),
            ], tight=True, spacing=8),
        )

        def close_with(answer: str):
            dialog.open = False
            approval_card.visible = False
            page.update()
            send_json({"type": "send_message", "payload": {"text": answer}})

        dialog.actions = [
            ft.TextButton("CANCEL", on_click=lambda e: close_with("no")),
            ft.FilledButton("APPROVE", on_click=lambda e: close_with("yes")),
            ft.TextButton("ALWAYS ALLOW THIS SESSION", on_click=lambda e: close_with("always")),
        ]
        try:
            # Flet versions differ: newer versions expose page.open(), while
            # older ones use page.dialog. The inline approval card is already
            # visible before this call, so modal failure cannot hide the
            # Allow/Cancel controls.
            if hasattr(page, "open"):
                page.open(dialog)
            else:
                page.dialog = dialog
                dialog.open = True
                page.update()
        except Exception as exc:
            asyncio.create_task(log_event("approval_popup_fallback", {"detail": str(exc)}))
            update_page()

    async def request_snapshot():
        if ws is not None:
            try:
                await ws.send(json.dumps({"type": "get_debug_snapshot", "payload": {}}))
                await ws.send(json.dumps({"type": "get_models", "payload": {}}))
                await ws.send(json.dumps({"type": "get_chat_model", "payload": {}}))
                await ws.send(json.dumps({"type": "get_plugins", "payload": {}}))
                await ws.send(json.dumps({"type": "get_skills", "payload": {}}))
                await ws.send(json.dumps({"type": "get_capabilities", "payload": {}}))
                await ws.send(json.dumps({"type": "get_health", "payload": {}}))
                await ws.send(json.dumps({"type": "get_microphone_status", "payload": {}}))
                await ws.send(json.dumps({"type": "get_screen_status", "payload": {}}))
            except Exception:
                pass

    # event / chat rendering
    IMPORTANT = {"error", "thought_failed", "watchdog_alert", "voice_playback_error", "connection"}

    def important(kind: str, payload: dict) -> bool:
        if kind in IMPORTANT:
            return True
        if kind == "component_health":
            return payload.get("status") == "unhealthy"
        if kind == "notice":
            return payload.get("level") == "error"
        return False

    def event_row(kind: str, payload: dict, when: float, is_important: bool) -> ft.Container:
        color = RED if is_important else (CYAN if kind in {"thought_progress", "memory_event"} else TEXT_DIM)
        payload_text = json.dumps(payload, ensure_ascii=False, default=str)
        if len(payload_text) > 600:
            payload_text = payload_text[:600] + "…"
        return ft.Container(
            bgcolor="#171118" if is_important else SURFACE,
            border=ft.Border.all(1, "#4A2930" if is_important else BORDER),
            border_radius=7, padding=9,
            content=ft.Column([
                ft.Row([label(datetime.fromtimestamp(when).strftime("%H:%M:%S.%f")[:-3], 9),
                        label(kind.upper(), 9, color)], spacing=8),
                txt(payload_text, 10, TEXT_DIM, mono=True, selectable=True),
            ], spacing=5),
        )

    def refresh_event_list():
        event_list.controls.clear()
        needle = (search_field.value or event_filter).lower().strip()
        rows = []
        for kind, payload, when in event_records[-500:]:
            imp = important(kind, payload)
            if not show_all_events and not imp:
                continue
            raw = kind + " " + json.dumps(payload, default=str)
            if needle and needle not in raw.lower():
                continue
            rows.append(event_row(kind, payload, when, imp))
        event_list.controls.extend(reversed(rows[-250:]))
        event_count_text.value = f"{len(event_records)} EVENTS"

    async def log_event(kind: str, payload: dict):
        if not important(kind, payload):
            return
        if event_records and event_records[-1][0] == kind and event_records[-1][1] == payload:
            return
        event_records.append((kind, payload, time.time()))
        if len(event_records) > 1000:
            del event_records[:-1000]
        refresh_event_list()

    def add_chat(role: str, text_value: str, msg_id: str | None = None) -> ft.Container:
        is_user = role in {"user", "human"}
        bubble = ft.Container(
            bgcolor="#111A28" if is_user else "#101A17",
            border=ft.Border.all(1, "#273B5A" if is_user else "#254239"),
            border_radius=9, padding=11,
            content=ft.Column([
                ft.Row([
                    label("YOU" if is_user else "SAM", 9, BLUE if is_user else MINT,
                          weight=ft.FontWeight.W_600),
                    label(datetime.now().strftime("%H:%M:%S"), 9),
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                txt(text_value or "…", 13, TEXT, selectable=True),
            ], spacing=5),
        )
        chat_list.controls.append(bubble)
        chat_messages.append({"role": role, "text": text_value, "id": msg_id})
        if msg_id:
            message_containers[msg_id] = bubble
        return bubble

    def update_chat(container: ft.Container, text_value: str):
        col = container.content
        if isinstance(col, ft.Column) and len(col.controls) >= 2:
            col.controls[-1] = txt(text_value or "…", 13, TEXT, selectable=True)

    async def choose_chat_file(e=None):
        nonlocal selected_chat_file
        files = await file_picker.pick_files(allow_multiple=False)
        if files and files[0].path:
            selected_chat_file = files[0].path
            input_field.hint_text = f"Ask about {files[0].name} (text files up to 32 KB)"
            update_page()

    async def send_message(e=None):
        nonlocal selected_chat_file
        text_value = (input_field.value or "").strip()
        if not text_value or ws is None:
            return
        add_chat("user", text_value)
        input_field.value = ""
        attached = selected_chat_file
        selected_chat_file = None
        try:
            await ws.send(json.dumps({"type": "send_message", "payload": {"text": text_value, "file_path": attached}}))
        except Exception as exc:
            await log_event("error", {"detail": f"send failed: {exc}"})
        update_page()

    async def on_input_submit(e):
        await send_message(e)

    # navigation
    views = [
        ("chat", ft.Icons.CHAT_BUBBLE_OUTLINE, "Chat"),
        ("models", ft.Icons.MEMORY_ROUNDED, "Models"),
        ("voice", ft.Icons.GRAPHIC_EQ_OUTLINED, "Voice"),
        ("overview", ft.Icons.DASHBOARD_OUTLINED, "Overview"),
        ("memory", ft.Icons.STORAGE_OUTLINED, "Memory"),
        ("plugins", ft.Icons.HUB_OUTLINED, "Ecosystem"),
        ("system", ft.Icons.MONITOR_HEART_OUTLINED, "System"),
        ("events", ft.Icons.TIMELINE_OUTLINED, "Events"),
        ("cognition", ft.Icons.PSYCHOLOGY_OUTLINED, "Cognition"),
        ("autonomy", ft.Icons.ACCOUNT_TREE_OUTLINED, "Autonomy"),
    ]

    def nav_button(view_id: str, icon: str, title: str) -> ft.Container:
        active = view_id == current_view
        return ft.Container(
            bgcolor="#182330" if active else None,
            border=ft.Border.only(left=ft.BorderSide(2, MINT if active else "transparent")),
            border_radius=6, padding=ft.Padding.symmetric(horizontal=10, vertical=8),
            on_click=lambda e, v=view_id: switch_view(v),
            tooltip=title,
            content=ft.Row([
                ft.Icon(icon, size=18, color=MINT if active else TEXT_DIM),
                txt(title, 12, TEXT if active else TEXT_DIM, weight=ft.FontWeight.W_500),
            ], spacing=10),
        )

    def rebuild_nav():
        nav_col.controls.clear()
        for item in views[:3]:
            nav_col.controls.append(nav_button(*item))
        nav_col.controls.append(ft.Container(height=12))
        nav_col.controls.append(ft.TextButton("LESS" if advanced_open else "MORE", on_click=toggle_advanced))
        if advanced_open or current_view in {item[0] for item in views[3:]}:
            for item in views[3:]:
                nav_col.controls.append(nav_button(*item))

    def toggle_advanced(e=None):
        nonlocal advanced_open
        advanced_open = not advanced_open
        rebuild_nav()
        update_page()

    def switch_view(view_id: str):
        nonlocal current_view
        current_view = view_id
        page_title.value = dict((v, t.upper()) for v, _, t in views).get(view_id, "SAM")
        page_subtitle.value = {
            "overview": "control plane / live telemetry",
            "chat": "Your workspace",
            "cognition": "brain / routing / reasoning telemetry",
            "autonomy": "mission / agents / Phase 7 authority",
            "memory": "memory / knowledge graph / learning",
            "models": "Choose a local model",
            "plugins": "skills / plugins / external capabilities",
            "system": "component health / performance / architecture",
            "events": "runtime event stream / incident filter",
            "voice": "voice runtime / state",
        }.get(view_id, "")
        rebuild_nav()
        render_current()
        update_page()

    # data helpers
    def snapshot_get(path: str, default=None):
        cur: Any = snapshot
        for part in path.split("."):
            if not isinstance(cur, dict):
                return default
            cur = cur.get(part, default)
        return cur

    def metric(label_text: str, value: str, detail: str = "", color: str = MINT) -> ft.Container:
        tile = card(ft.Column([
            label(label_text, 9), txt(value, 23, color, mono=True, weight=ft.FontWeight.W_600),
            label(detail, 9) if detail else ft.Container(height=2),
        ], spacing=4), padding=12, expand=True)
        return tile

    def progress_row(name: str, value: float, detail: str = "") -> ft.Column:
        return ft.Column([
            ft.Row([label(name, 10), label(f"{value:.1f}%", 10, TEXT)], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            ft.ProgressBar(value=value / 100.0, height=5, color=status_color("healthy") if value < 75 else (AMBER if value < 90 else RED), bgcolor=SURFACE_3),
            label(detail, 9) if detail else ft.Container(height=2),
        ], spacing=4)

    def key_value(name: str, value: Any, color: str = TEXT) -> ft.Row:
        return ft.Row([label(name, 10), txt(safe(value), 11, color, mono=True, expand=True)],
                      alignment=ft.MainAxisAlignment.SPACE_BETWEEN)

    # panels
    def render_overview():
        health = snapshot_get("health", {}) or {}
        perf = snapshot_get("performance", {}) or {}
        model = snapshot_get("model", {}) or {}
        auto = snapshot_get("autonomy", {}) or {}
        phase7 = snapshot_get("phase7", {}) or {}
        adapters = snapshot_get("architecture.adapters", []) or []
        overall = health.get("overall_status", "unknown")
        healthy = health.get("healthy_count", 0)
        total = health.get("total_count", 0)
        cpu = pct(perf.get("cpu_pct", perf.get("cpu", 0)))
        ram = pct(perf.get("ram_pct", perf.get("memory_pct", 0)))
        active_agents = len((snapshot_get("agents.active", []) or [])) if isinstance(snapshot_get("agents", {}), dict) else 0
        decisions = phase7.get("recent_decisions", []) or []
        last_decision = decisions[-1] if decisions else {}

        component_rows = []
        for c in (health.get("components", []) or [])[:18]:
            st = c.get("status", "unknown")
            component_rows.append(ft.Row([
                ft.Container(width=7, height=7, border_radius=4, bgcolor=status_color(st)),
                label(c.get("componentId", "?"), 10, TEXT, expand=True),
                label(st.upper(), 9, status_color(st)),
            ], spacing=8))

        content_col.controls = [
            ft.Row([
                metric("HEALTH", overall.upper(), f"{healthy}/{total} components healthy", status_color(overall)),
                metric("ACTIVE AGENTS", str(active_agents), "live execution branches", BLUE),
                metric("MODEL", safe(model.get("active_model") or model.get("current_model") or model.get("name")), "gateway", PURPLE),
                metric("PHASE 7", "READY" if phase7.get("available") else "OFFLINE", f"{len(phase7.get('missing_authorities', []))} missing authorities", MINT if phase7.get("available") else RED),
            ], spacing=10),
            ft.Row([
                card(ft.Column([
                    section_title("HOST PRESSURE", "real runtime telemetry"),
                    progress_row("CPU", cpu), progress_row("MEMORY", ram),
                    progress_row("DISK", pct(perf.get("disk_pct", 0))),
                ], spacing=14)),
                card(ft.Column([
                    section_title("CONTROL DECISION", "latest Phase 7 decision"),
                    txt(last_decision.get("action", "-").upper(), 28, MINT if last_decision else TEXT_DIM, mono=True, weight=ft.FontWeight.W_600),
                    txt(last_decision.get("reason", "No decision recorded."), 11, TEXT_DIM),
                    key_value("confidence", last_decision.get("confidence")),
                ], spacing=8)),
            ], spacing=10),
            ft.Row([
                card(ft.Column([section_title("COMPONENTS", "authoritative health summary"), *component_rows], spacing=7), expand=True),
                card(ft.Column([
                    section_title("ARCHITECTURE", "live application composition"),
                    key_value("adapters", len(adapters)),
                    key_value("router", snapshot_get("architecture.router")),
                    key_value("knowledge graph", type(snapshot_get("architecture.knowledge_graph", {})).__name__),
                    key_value("KAMS", snapshot_get("architecture.kams")),
                    key_value("trace events", snapshot_get("tracing.events") or snapshot_get("tracing.count")),
                ], spacing=8), expand=True),
            ], spacing=10),
        ]

    def render_chat():
        # A quiet assistant home screen; operational telemetry remains in
        # System and Events rather than dominating the conversation.
        orb = ft.Stack([
            ft.Container(width=94, height=94, border_radius=47,
                         border=ft.Border.all(1, "#224B64"), alignment=ft.Alignment.CENTER),
            ft.Container(width=76, height=76, border_radius=38,
                         border=ft.Border.all(2, "#327B98"), alignment=ft.Alignment.CENTER),
            ft.Container(width=58, height=58, border_radius=29,
                         bgcolor="#102735", border=ft.Border.all(1, CYAN),
                         content=ft.Icon(ft.Icons.AUTO_AWESOME_ROUNDED, size=28, color=CYAN),
                         alignment=ft.Alignment.CENTER),
        ], width=94, height=94, alignment=ft.Alignment.CENTER)
        controls = [
            ft.Container(content=ft.Column([
                orb,
                txt("SAM", 20, TEXT, weight=ft.FontWeight.W_600),
                voice_status,
                voice_activity,
                voice_heard,
                ft.Row([screen_button, vision_button], alignment=ft.MainAxisAlignment.CENTER),
                ft.Row([confirm_screen_button, cancel_screen_button], alignment=ft.MainAxisAlignment.CENTER),
                screen_target_preview,
                screen_status,
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=6),
            alignment=ft.Alignment.CENTER, padding=ft.Padding.symmetric(vertical=8)),
            file_activity_panel,
            approval_card,
            working_panel,
            card(ft.Column([chat_list, ft.Container(
                content=ft.Row([ft.IconButton(icon=ft.Icons.ATTACH_FILE, icon_color=BLUE, on_click=choose_chat_file, tooltip="Choose a local text file"), input_field, ft.IconButton(icon=ft.Icons.SEND_ROUNDED, icon_color=MINT, on_click=send_message, tooltip="Send")], spacing=8),
                border=ft.Border.only(top=ft.BorderSide(1, BORDER)), padding=ft.Padding.only(top=10),
            ), label("Enter to send  •  Shift+Enter for a new line", 9)], expand=True, spacing=8), expand=True),
        ]
        content_col.controls = controls

    def render_cognition():
        brain = snapshot_get("brain", {}) or {}
        router = snapshot_get("architecture.router")
        tools = snapshot_get("tools", "") or ""
        thought_events = [(k, p, w) for k, p, w in event_records if k.startswith("thought_")][-40:]
        timeline = []
        for k, p, when in reversed(thought_events):
            timeline.append(ft.Container(
                border=ft.Border.only(left=ft.BorderSide(2, CYAN if "progress" in k else MINT)),
                padding=ft.Padding.only(left=10, bottom=7),
                content=ft.Column([label(datetime.fromtimestamp(when).strftime("%H:%M:%S"), 9),
                                   txt(k.replace("_", " ").title(), 11, TEXT),
                                   label((p.get("text") or (p.get("message") or {}).get("content") or p.get("detail") or "")[:240], 9)], spacing=3)))
        content_col.controls = [
            ft.Row([
                card(ft.Column([section_title("BRAIN", "live status()"),
                                key_value("identity", brain.get("identity")),
                                key_value("active", brain.get("active")),
                                key_value("reasoning quality", brain.get("reasoning_quality")),
                                key_value("response_style", brain.get("response_style")),
                                key_value("episodes", snapshot_get("brain.memory.episodes"))], spacing=8), expand=True),
                card(ft.Column([section_title("ROUTING", "request dispatch boundary"),
                                key_value("router", router),
                                key_value("inference rules", snapshot_get("brain.reasoning.rules")),
                                key_value("working facts", snapshot_get("brain.reasoning.working_facts")),
                                key_value("inferences", snapshot_get("brain.reasoning.inferences_drawn"))], spacing=8), expand=True),
            ], spacing=10),
            card(ft.Column([section_title("AVAILABLE TOOLS", "full registry remains available to SAM"),
                           txt(f"{tools.count(chr(10)) + 1} registry lines" if tools else "No tool registry available.", 11, TEXT_DIM)], spacing=8)),
            card(ft.Column([section_title("THOUGHT TIMELINE", "recent brain telemetry"),
                           ft.Column(timeline, scroll=ft.ScrollMode.AUTO, height=340) if timeline else label("No thought telemetry yet.")], spacing=8), expand=True),
        ]

    def render_autonomy():
        auto = snapshot_get("autonomy", {}) or {}
        agents = snapshot_get("agents", {}) or {}
        orch = snapshot_get("orchestrator", {}) or {}
        p7 = snapshot_get("phase7", {}) or {}
        auth_rows = []
        for a in p7.get("authorities", []) or []:
            auth_rows.append(ft.Row([label(a.get("name"), 10, TEXT, expand=True), label(a.get("component"), 9, BLUE), label(a.get("source"), 9)], spacing=8))
        decision_rows = []
        for d in reversed((p7.get("recent_decisions") or [])[-12:]):
            decision_rows.append(ft.Row([label(d.get("action", "-").upper(), 9, MINT), label(d.get("reason", ""), 9, TEXT_DIM, expand=True), label(f"c={float(d.get('confidence',0)):.2f}", 9)], spacing=10))
        content_col.controls = [
            ft.Row([
                metric("MISSIONS", len(auto.get("missions", []) or []), "stored missions", BLUE),
                metric("ACTIVE TASKS", len(auto.get("active_tasks", []) or []), "autonomy core", MINT),
                metric("ORCHESTRATOR", len(orch.get("active", []) or []) if isinstance(orch, dict) else "-", "active sub-agents", PURPLE),
                metric("AUTHORITY GAPS", len(p7.get("missing_authorities", []) or []), "Phase 7", RED if p7.get("missing_authorities") else MINT),
            ], spacing=10),
            ft.Row([
                card(ft.Column([section_title("AUTHORITIES", "Phase 7 single-source bindings"), *auth_rows,
                                label("missing: " + (", ".join(p7.get("missing_authorities", [])) or "none"), 9, RED if p7.get("missing_authorities") else MINT)], spacing=7), expand=True),
                card(ft.Column([section_title("DECISION LOG", "unified autonomy controller"), *decision_rows], spacing=7), expand=True),
            ], spacing=10),
            card(ft.Column([section_title("MISSION STATE", "current activity"),
                           label(f"{len(auto.get('missions', []) or [])} missions · {len(auto.get('active_tasks', []) or [])} active tasks", 11),
                           label("No active mission." if not auto.get("active_tasks") else "Tasks are running.", 10)], spacing=8), expand=True),
        ]

    def render_memory():
        mem = snapshot_get("memory", {}) or {}
        kg = snapshot_get("architecture.knowledge_graph", {}) or {}
        brain_mem = snapshot_get("brain.memory", {}) or {}
        content_col.controls = [
            ft.Row([
                metric("EPISODES", brain_mem.get("episodes", "-"), "long-term memory", BLUE),
                metric("SEMANTIC", snapshot_get("brain.semantic_memory.chunks", "-"), "knowledge chunks", PURPLE),
                metric("KG NODES", kg.get("nodes", kg.get("node_count", "-")) if isinstance(kg, dict) else "-", "knowledge graph", CYAN),
                metric("MEMORY SNAPSHOT", "AVAILABLE" if mem else "LIMITED", "live introspection", MINT if mem else TEXT_DIM),
            ], spacing=10),
            card(ft.Column([section_title("MEMORY STATE", "read-only live snapshot"),
                           txt(json.dumps(mem, indent=2, default=str)[:10000] if mem else "Memory snapshot is not exposed by the current adapter.", 9, TEXT_DIM, mono=True, selectable=True)], spacing=8), expand=True),
            card(ft.Column([section_title("KNOWLEDGE GRAPH", "composition-level statistics"),
                           txt(json.dumps(kg, indent=2, default=str)[:6000], 9, TEXT_DIM, mono=True, selectable=True)], spacing=8)),
        ]

    def model_card(row: dict) -> ft.Container:
        mid = str(row.get("id") or row.get("name") or "model")
        installed = bool(row.get("installed"))
        capabilities = row.get("capabilities") or []
        chat_capable = "chat" in capabilities
        is_active_chat_model = row.get("runtime") == chat_model.get("backend") and (
            mid == chat_model.get("model") or mid.split(":", 1)[-1] == chat_model.get("model"))
        is_coding_model = row.get("runtime") == "ollama" and mid.split(":", 1)[-1] == chat_model.get("coding_model")
        def use_for_chat(e):
            send_json({"type": "switch_chat_model", "payload": {"model_id": mid}})
        def download(e):
            send_json({"type": "install_model", "payload": {"model_id": mid}})
        def use_for_coding(e):
            send_json({"type": "switch_coding_model", "payload": {"model_id": mid}})
        try:
            size = f"{float(row['ram_mb']) / 1024:.0f} GB RAM suggested" if row.get("ram_mb") else ""
        except (ValueError, TypeError):
            size = ""
        tile = card(ft.Column([
            ft.Row([txt(row.get("name") or mid, 15, TEXT, weight=ft.FontWeight.W_600, expand=True),
                    label("IN USE", 10, MINT) if is_active_chat_model else
                    label("ON YOUR PC" if installed else "DOWNLOAD", 10, MINT if installed else AMBER)], spacing=8),
            label("CODING MODEL", 10, BLUE) if is_coding_model else ft.Container(),
            txt(row.get("description") or "Local Ollama model", 11, TEXT_DIM),
            label(size, 10) if size else ft.Container(),
            ft.Row([ft.FilledButton("CURRENT MODEL" if is_active_chat_model else "SWITCH TO THIS" if installed else "DOWNLOAD & USE",
                                    on_click=use_for_chat, disabled=is_active_chat_model or not chat_capable or bool(ollama_error),
                                    icon=ft.Icons.CHAT_BUBBLE_OUTLINE),
                    ft.OutlinedButton("DOWNLOAD ONLY", on_click=download, disabled=installed or bool(ollama_error))
                    if not installed and row.get("runtime") == "ollama" else ft.Container(),
                    ft.OutlinedButton("CODING MODEL" if is_coding_model else "USE FOR CODING",
                                      on_click=use_for_coding, disabled=is_coding_model or bool(ollama_error))
                    if installed else ft.Container()], spacing=8, wrap=True),
        ], spacing=9))
        return tile

    def render_models():
        search = (model_search.value or "").casefold().strip()
        matching = [r for r in model_rows if isinstance(r, dict) and r.get("runtime") == "ollama" and
                    (search in (str(r.get("name") or "") + " " + str(r.get("id") or "") + " " +
                                " ".join(map(str, r.get("capabilities") or []))).casefold())]
        installed = [r for r in matching if r.get("installed")]
        available = [r for r in matching if not r.get("installed")]
        current_chat_card = card(ft.Column([
            section_title("YOUR MODELS", "Change the model whenever you like"),
            txt(chat_model.get("model") or "Waiting for model status", 19, MINT, weight=ft.FontWeight.W_600),
            label(f"Coding: {chat_model.get('coding_model') or 'uses chat model'}", 10, BLUE),
            label(model_operation, 10, BLUE) if model_operation else ft.Container(),
            label(chat_model_error or ollama_error, 10, RED) if chat_model_error or ollama_error else ft.Container(),
        ], spacing=6))
        content_col.controls = [
            current_chat_card,
            ft.Row([model_search,
                    ft.OutlinedButton("SEARCH", on_click=lambda e: (render_current(), update_page())),
                    ft.OutlinedButton("REFRESH", on_click=lambda e: send_json({"type": "get_models", "payload": {}}))], spacing=8),
            section_title(f"INSTALLED ({len(installed)})", "Ready to use"),
            ft.Column([model_card(r) for r in installed] or [label("No installed models found. Check Ollama or refresh.")], spacing=10),
            section_title(f"DISCOVER ({len(available)})", "Download a model to use it locally"),
            ft.Column([model_card(r) for r in (available if show_all_models or search else available[:6])]
                      or [label("No matching models. Try another search.")], spacing=10),
            ft.TextButton("SHOW ALL MODELS" if not show_all_models else "SHOW FEWER MODELS",
                          on_click=toggle_models) if len(available) > 6 and not search else ft.Container(),
        ]

    def toggle_models(e=None):
        nonlocal show_all_models
        show_all_models = not show_all_models
        render_current()
        update_page()

    model_search.on_submit = lambda e: (render_current(), update_page()) if current_view == "models" else None

    def plugin_card(row: dict) -> ft.Container:
        pid = row.get("id", "plugin")
        enabled = bool(row.get("enabled"))
        def toggle(e):
            send_json({"type": "enable_plugin" if not enabled else "disable_plugin", "payload": {"plugin_id": pid}})
        return card(ft.Row([
            ft.Column([txt(row.get("name", pid), 12, TEXT, mono=True), label(row.get("description", "")[:260], 9)], expand=True, spacing=3),
            label("ENABLED" if enabled else "DISABLED", 9, MINT if enabled else TEXT_DIM),
            ft.OutlinedButton("DISABLE" if enabled else "ENABLE", on_click=toggle),
        ], spacing=10))

    def render_plugins():
        # One surface for SAM's software ecosystem; skills and external
        # capabilities are deliberately compact instead of becoming more
        # permanent sidebar destinations.
        def skill_row(row):
            sid=row.get("id","?")
            return ft.Container(
                bgcolor=SURFACE_2, border=ft.Border.all(1,BORDER), border_radius=7, padding=9,
                content=ft.Row([
                    ft.Icon(ft.Icons.AUTO_AWESOME_OUTLINED, size=17, color=MINT if row.get("enabled") else TEXT_DIM),
                    ft.Column([txt(row.get("name",sid),11,TEXT,weight=ft.FontWeight.W_500), label(row.get("description",""),9)], spacing=2, expand=True),
                    ft.Switch(value=bool(row.get("enabled")), on_change=lambda e, s=sid: send_json({"type":"enable_skill" if e.control.value else "disable_skill","payload":{"skill_id":s}})),
                ], spacing=9))

        def capability_row(row):
            cid=row.get("id","?"); st=str(row.get("state","")); running=st=="running"; ready=st in {"ready","running"}
            controls=[]
            if st=="pending_approval":
                controls.append(ft.OutlinedButton("APPROVE", on_click=lambda e,c=cid: send_json({"type":"approve_capability","payload":{"capability_id":c,"allow_network":bool(row.get("network_required"))}})))
            if ready and not running:
                controls.append(ft.OutlinedButton("START", on_click=lambda e,c=cid: send_json({"type":"start_capability","payload":{"capability_id":c}})))
            elif running:
                controls.append(ft.OutlinedButton("STOP", on_click=lambda e,c=cid: send_json({"type":"stop_capability","payload":{"capability_id":c}})))
            return ft.Container(bgcolor=SURFACE_2,border=ft.Border.all(1,BORDER),border_radius=7,padding=9,
                content=ft.Row([
                    ft.Icon(ft.Icons.PUBLIC, size=17, color=MINT if running else BLUE),
                    ft.Column([txt(row.get("name",cid),11,TEXT,weight=ft.FontWeight.W_500), label(f"{st.upper()} · {row.get('source_url','')}"[:100],9)],spacing=2,expand=True),
                    *controls,
                ],spacing=8))

        def install_capability(e=None):
            url=(capability_url_field.value or "").strip()
            if url:
                capability_install_status.value = "Cloning and inspecting repository..."
                capability_install_status.color = BLUE
                send_json({"type":"install_capability","payload":{"repo_url":url}})
                update_page()
        async def choose_skill_zip(e=None):
            files = await file_picker.pick_files(allow_multiple=False,
                                                 file_type=ft.FilePickerFileType.CUSTOM,
                                                 allowed_extensions=["zip"])
            if files and files[0].path:
                skill_zip_field.value = files[0].path
                update_page()

        def install_skill(e=None):
            path=(skill_zip_field.value or "").strip()
            if path:
                send_json({"type":"install_skill","payload":{"github_url":path} if path.startswith("https://github.com/") else {"zip_path":path}})
        content_col.controls=[
            ft.Row([metric("SKILLS",str(len(skill_rows)),"instruction packs",MINT),metric("EXTERNAL",str(len(capability_rows)),"managed repositories",BLUE)],spacing=10),
            card(ft.Column([
                section_title("ADD CAPABILITY","explicit operator action"),
                ft.Row([capability_url_field, ft.OutlinedButton("INSTALL", on_click=install_capability)],spacing=8),
                capability_install_status,
                ft.Row([skill_zip_field, ft.OutlinedButton("CHOOSE ZIP", on_click=choose_skill_zip), ft.OutlinedButton("IMPORT SKILL", on_click=install_skill)],spacing=8),
                label("Install only acquires and inspects. External execution still requires approval.",9),
            ],spacing=8)),
            ft.Row([
                card(ft.Column([section_title("SKILLS","inert instructions selected per request"), *(skill_row(r) for r in skill_rows), label("Skills never execute code; they only contribute matched instructions to cognition.",9)],spacing=7),expand=True),
                card(ft.Column([section_title("EXTERNAL CAPABILITIES","managed software, approval-gated"), *(capability_row(r) for r in capability_rows), label("Repository code runs only after explicit approval and policy checks.",9)],spacing=7),expand=True),
            ],spacing=10),
        ]

    def render_system():
        health = snapshot_get("health", {}) or {}
        components = health.get("components", []) or []
        rows = []
        for c in components:
            rows.append(ft.Container(border=ft.Border.only(bottom=ft.BorderSide(1, BORDER)), padding=ft.Padding.symmetric(vertical=8),
                content=ft.Column([
                    ft.Row([ft.Container(width=7, height=7, border_radius=4, bgcolor=status_color(c.get("status"))), label(c.get("componentId"), 10, TEXT, expand=True), label(c.get("status", "unknown").upper(), 9, status_color(c.get("status")))], spacing=8),
                    label(c.get("detail", ""), 9),
                    label(json.dumps(c.get("metrics", {}), default=str)[:500], 9, TEXT_DIM),
                ], spacing=3)))
        arch = snapshot_get("architecture", {}) or {}
        content_col.controls = [
            card(ft.Row([metric("OVERALL", health.get("overall_status", "unknown").upper(), "health supervisor", status_color(health.get("overall_status"))),
                         metric("TOTAL", health.get("total_count", 0), "components", BLUE),
                         metric("DEGRADED", health.get("degraded_count", 0), "components", AMBER),
                         metric("UNHEALTHY", health.get("unhealthy_count", 0), "components", RED)], spacing=10)),
            ft.Row([
                card(ft.Column([section_title("COMPONENT HEALTH", "authoritative health_check() aggregation"), ft.Column(rows, scroll=ft.ScrollMode.AUTO, height=480)], spacing=8), expand=True),
                card(ft.Column([section_title("ARCHITECTURE", "composition graph"),
                                key_value("adapters", len(arch.get("adapters", []) or [])),
                                label(", ".join(arch.get("adapters", []) or []), 9),
                                key_value("router", arch.get("router")), key_value("KAMS", arch.get("kams"))], spacing=8), expand=True),
            ], spacing=10),
        ]

    def render_events():
        refresh_event_list()
        content_col.controls = [
            card(ft.Row([
                ft.Container(content=search_field, expand=True),
                ft.OutlinedButton("CLEAR", on_click=clear_events),
            ], spacing=8)),
            card(ft.Column([event_list], expand=True), expand=True),
        ]

    def toggle_event_filter(e):
        nonlocal show_all_events
        show_all_events = not show_all_events
        render_events(); update_page()

    def clear_events(e):
        event_records.clear(); refresh_event_list(); update_page()

    def render_voice():
        def set_mode(mode: str):
            send_json({"type": "voice_set_mode", "payload": {"mode": mode}})
        content_col.controls = [
            card(ft.Column([section_title("VOICE RUNTIME", "existing voice bridge; no fake input device"),
                           voice_backend,
                           key_value("mode", snapshot_get("voice.mode")),
                           key_value("phase", snapshot_get("voice.phase")),
                           key_value("available", snapshot_get("voice.available")),
                           voice_activity, voice_heard], spacing=8)),
            card(ft.Row([ft.OutlinedButton("OFF", on_click=lambda e: set_mode("off")),
                         ft.OutlinedButton("PUSH TO TALK", on_click=lambda e: set_mode("push_to_talk")),
                         ft.OutlinedButton("CONTINUOUS", on_click=lambda e: set_mode("continuous")),
                         ft.OutlinedButton("WAKE WORD", on_click=lambda e: set_mode("wake_word"))], wrap=True, spacing=8)),
            label("Audio capture remains device/runtime dependent. The controls above only address the existing voice protocol.", 9),
        ]

    def render_current():
        renderers = {"overview": render_overview, "chat": render_chat, "cognition": render_cognition,
                     "autonomy": render_autonomy, "memory": render_memory, "models": render_models,
                     "plugins": render_plugins, "system": render_system, "events": render_events,
                     "voice": render_voice}
        try:
            renderers.get(current_view, render_overview)()
        except Exception as exc:
            logging.exception("Could not render %s", current_view)
            content_col.controls = [card(ft.Column([
                txt("This page could not load", 18, RED),
                txt(str(exc), 11, TEXT, selectable=True),
            ], spacing=8))]

    # inbound protocol
    audio_playback_lock = asyncio.Lock()

    async def play_voice_reply(audio_bytes: bytes, mime_type: str | None):
        try:
            async with audio_playback_lock:
                await asyncio.to_thread(_play_local_audio, audio_bytes, mime_type)
        except Exception as exc:
            voice_status.value = f"Voice playback failed: {exc}"
            voice_status.color = RED
            await log_event("voice_playback_error", {"detail": str(exc)})
            update_page()

    async def handle_message(raw: str):
        nonlocal session_id, snapshot, model_rows, plugin_rows, skill_rows, capability_rows, chat_model, chat_model_error, ollama_error, model_operation, mic_enabled, screen_enabled, pending_screen_click
        try:
            data = json.loads(raw)
            kind = data.get("type", "unknown")
            payload = data.get("payload", {}) or {}
        except Exception as exc:
            await log_event("error", {"detail": f"invalid JSON: {exc}"})
            return

        if kind == "voice_audio":
            # Never add base64 audio to the events list (or JSON debug logs).
            try:
                encoded = payload.get("audio", "")
                if len(encoded) > 14_000_000:
                    raise ValueError("voice reply exceeds the audio size limit")
                audio_bytes = base64.b64decode(encoded, validate=True)
                asyncio.create_task(play_voice_reply(audio_bytes, payload.get("mimeType")))
                voice_status.value = "Voice: playing reply"
                voice_status.color = MINT
                await log_event(kind, {"bytes": len(audio_bytes), "mimeType": payload.get("mimeType")})
            except Exception as exc:
                await log_event("voice_playback_error", {"detail": str(exc)})
            return

        await log_event(kind, payload)

        if kind == "session_ready":
            sess = payload.get("session", {})
            session_id = sess.get("id")
            hist = payload.get("history", []) or []
            chat_list.controls.clear(); chat_messages.clear(); message_containers.clear()
            file_activity_panel.visible = False
            approval_card.visible = False
            for item in hist:
                add_chat(item.get("role", "assistant"), item.get("content", ""), item.get("id"))
            health = payload.get("health", {})
            snapshot["health"] = health
            health_text.value = f"HEALTH {health.get('overall_status','-').upper()}"
            health_text.visible = health.get("overall_status", "healthy").lower() not in {"healthy", "unknown"}
            health_badge.visible = health_text.visible
            component_text.value = f"{health.get('total_count',0)} COMPONENTS"
            # The control deck has a local speaker; enable spoken text replies
            # for this session. The server microphone has its own session.
            send_json({"type": "voice_set_mode", "payload": {"mode": "wake_word"}})
            voice_status.value = "Voice: enabling…"
            render_current(); update_page()

        elif kind == "voice_mode_changed":
            voice_status.value = f"Voice: {payload.get('mode', 'unknown')}"
            voice_status.color = MINT if payload.get("mode") != "off" else TEXT_DIM

        elif kind == "microphone_status" or (kind == "notice" and "microphone_enabled" in payload):
            mic_enabled = bool(payload.get("enabled", payload.get("microphone_enabled", False)))
            microphone_button.disabled = kind == "microphone_status" and not payload.get("available", False)
            microphone_button.text = "MIC ON · TURN OFF" if mic_enabled else "MIC OFF · TURN ON"
            if payload.get("tts"):
                voice_backend.value = "Speaking with " + str(payload["tts"])
            if not mic_enabled:
                voice_activity.value = "Desktop microphone off"
                voice_activity.color = TEXT_DIM

        elif kind == "screen_status" or (kind == "notice" and "screen_enabled" in payload):
            screen_enabled = bool(payload.get("enabled", payload.get("screen_enabled", False)))
            screen_button.text = "SCREEN ON · TURN OFF" if screen_enabled else "SCREEN OFF · TURN ON"
            screen_status.value = ("Screen awareness on" if screen_enabled else "Screen awareness off")
            if kind == "screen_status" and screen_enabled and not payload.get("vision_ready"):
                screen_status.value += " · active window only; local vision model not configured"
            screen_status.color = MINT if screen_enabled else TEXT_DIM

        elif kind == "notice" and payload.get("activity") == "screen":
            if payload.get("state") == "window_changed":
                screen_status.value = "Active: " + str(payload.get("window", ""))[:65]
            elif payload.get("state") == "observed":
                screen_status.value = "SAM sees: " + str(payload.get("summary", ""))[:120]
            elif payload.get("state") == "target_proposed":
                screen_target_preview.src = "data:image/jpeg;base64," + payload.get("preview", "")
                screen_target_preview.visible = True

        elif kind == "voice_state_changed":
            state = payload.get("voice", {}) or {}
            phase = state.get("phase", "idle")
            source = "Desktop microphone" if payload.get("source") == "desktop_microphone" else "Voice"
            voice_activity.value = f"{source}: {'speech detected' if payload.get('listening') else phase.replace('_', ' ')}"
            voice_activity.color = MINT if payload.get("listening") or phase in {"listening", "transcribing"} else TEXT_DIM

        elif kind == "voice_transcript":
            transcript = str(payload.get("transcript") or "").strip()
            if transcript:
                voice_heard.value = f"Heard: {transcript}"
                voice_heard.color = TEXT
                voice_activity.value = "Transcribing complete" if payload.get("isFinal") else "Transcribing"

        elif kind == "notice" and payload.get("activity") == "file":
            file_activity_panel.visible = True
            state = payload.get("state")
            file_activity_title.value = ("Looking at Desktop files…" if state == "working"
                                         else "Desktop files · just checked")
            file_activity_detail.value = ("Reading file names" if state == "working"
                                          else str(payload.get("summary", "")))

        elif kind == "notice" and payload.get("approval_required"):
            approval_title.value = str(payload.get("title") or "Permission required")
            approval_detail.value = str(payload.get("detail") or "SAM is waiting for permission to continue.")
            approval_card.visible = True
            update_page()
            show_approval_popup(payload)

        elif kind == "notice" and payload.get("level") == "error":
            voice_status.value = "Voice error: " + str(payload.get("notice", "see Events"))[:90]
            voice_status.color = RED
        elif kind == "notice" and payload.get("notice") == "Voice played through the local speaker":
            voice_status.value = "Voice: played on local speaker"
            voice_status.color = MINT

        elif kind == "message_created":
            msg = payload.get("message", {})
            if msg.get("role") == "assistant":
                add_chat("assistant", msg.get("content") or "…", msg.get("id"))

        elif kind == "thought_started":
            begin_working()
            msg = payload.get("message", {})
            if msg.get("id") and msg.get("id") not in message_containers:
                add_chat("assistant", "…thinking…", msg.get("id"))

        elif kind == "thought_progress":
            if payload.get("type") in {"task_started", "task_phase", "task_step_started", "task_step_completed", "task_replanning"}:
                update_working(payload)

        elif kind == "thought_complete":
            working_panel.visible = False
            working_rows.clear()

        elif kind in {"message_updated", "thought_failed"}:
            if kind == "thought_failed":
                working_panel.visible = False
            msg = payload.get("message", {})
            mid = msg.get("id")
            content = msg.get("content") or payload.get("detail", "")
            proposed = re.search(r"/screen confirm ([0-9a-f]{8})", content)
            if proposed:
                pending_screen_click = proposed.group(1)
                confirm_screen_button.visible = True
                cancel_screen_button.visible = True
            elif content.startswith(("I sent one click", "Pending visual clicks cancelled.",
                                     "The proposed click expired", "The screen changed since")):
                pending_screen_click = ""
                confirm_screen_button.visible = False
                cancel_screen_button.visible = False
                screen_target_preview.visible = False
            target = message_containers.get(mid)
            if target is not None:
                update_chat(target, content)
            elif content:
                add_chat("assistant", content, mid)

        elif kind == "health":
            snapshot["health"] = payload
            health_text.value = f"HEALTH {payload.get('overall_status','-').upper()}"
            health_text.visible = payload.get("overall_status", "healthy").lower() not in {"healthy", "unknown"}
            health_badge.visible = health_text.visible
            component_text.value = f"{payload.get('total_count',0)} COMPONENTS"
            if current_view in {"overview", "system"}:
                render_current()

        elif kind == "models":
            model_rows = payload.get("models", []) or []
            ollama_error = f"Ollama is unavailable: {payload['ollama_error']}" if payload.get("ollama_error") else None
            if current_view == "models": render_current()

        elif kind == "model_operation":
            model_operation = f"{payload.get('state', 'working').capitalize()} {payload.get('model_id', '')}. This may take a while."
            if current_view == "models": render_current()

        elif kind == "model_installed":
            model_operation = f"Downloaded {payload.get('model_id', 'model')}. Ready to switch."
            if current_view == "models": render_current()

        elif kind == "chat_model":
            chat_model = payload or {}
            chat_model_error = None
            if current_view == "models": render_current()

        elif kind == "chat_model_switched":
            chat_model = {**chat_model, **(payload or {})}
            chat_model_error = None
            model_operation = f"Now using {chat_model.get('model', 'selected model')}."
            if current_view == "models": render_current()

        elif kind == "coding_model_switched":
            chat_model["coding_model"] = payload.get("model")
            model_operation = f"Coding requests now use {payload.get('model')}."
            chat_model_error = None
            if current_view == "models": render_current()

        elif kind == "error" and payload.get("code") in {"switch_failed", "install_failed", "not_found"}:
            chat_model_error = payload.get("detail", "Model operation failed.")
            model_operation = ""
            if current_view == "models": render_current()

        elif kind == "plugins":
            plugin_rows = payload.get("plugins", []) or []
            if current_view == "plugins": render_plugins()

        elif kind == "skill_installed":
            pass

        elif kind == "skills":
            skill_rows = payload.get("skills", []) or []
            ecosystem_text.value = f"{len(skill_rows) + len(capability_rows)} CAP"
            if current_view == "plugins": render_plugins()

        elif kind == "capability_install_status":
            capability_install_status.value = payload.get("detail", "")
            capability_install_status.color = RED if payload.get("state") == "failed" else MINT if payload.get("state") == "complete" else BLUE
            if current_view == "plugins": render_plugins()

        elif kind == "capabilities":
            capability_rows = payload.get("capabilities", []) or []
            ecosystem_text.value = f"{len(skill_rows) + len(capability_rows)} CAP"
            if current_view == "plugins": render_plugins()

        elif kind == "debug_snapshot":
            snapshot = payload
            health = payload.get("health", {}) or {}
            health_text.value = f"HEALTH {health.get('overall_status','-').upper()}"
            health_text.visible = health.get("overall_status", "healthy").lower() not in {"healthy", "unknown"}
            health_badge.visible = health_text.visible
            component_text.value = f"{health.get('total_count',0)} COMPONENTS"
            # Chat controls are already mounted. Rebuilding the input's parent on
            # every telemetry snapshot can drop keyboard focus while typing.
            if current_view not in {"events", "chat"}:
                render_current()

        elif kind == "runtime_status" and payload.get("type") == "watchdog_snapshot":
            # Snapshot telemetry can be partial; preserve the full debug snapshot.
            snapshot.setdefault("health", {})
            snapshot["health"].update({k: payload.get(k) for k in ("overall_status", "total_count", "healthy_count", "degraded_count", "unhealthy_count") if k in payload})
            if current_view in {"overview", "system", "autonomy"}: render_current()

        elif kind == "error":
            health_text.value = "HEALTH ERROR"
            health_text.color = RED
            if payload.get("code") in {"unavailable", "handler_error", "bad_payload"}:
                voice_status.value = f"Voice/control error: {payload.get('detail', payload.get('message', 'see Events'))}"
                voice_status.color = RED

        update_page()

    async def connect_loop():
        nonlocal ws, connected_url
        while True:
            last_exc = None
            for host in CANDIDATE_HOSTS:
                url = f"ws://{host}:{SAM_PORT}"
                try:
                    conn_text.value = f"CONNECTING {host}"; conn_text.color = AMBER; conn_dot.bgcolor = AMBER; update_page()
                    ws = await asyncio.wait_for(websockets.connect(url, ping_interval=20, ping_timeout=300), timeout=4)
                    connected_url = url
                    break
                except Exception as exc:
                    last_exc = exc
                    ws = None
            if ws is None:
                set_connection(False, "disconnected")
                await log_event("connection", {"detail": f"backend unavailable: {last_exc}"})
                update_page(); await asyncio.sleep(3); continue
            try:
                set_connection(True, "connected")
                auth_raw = await asyncio.wait_for(ws.recv(), timeout=15)
                auth_msg = json.loads(auth_raw)
                if auth_msg.get("type") != "auth_challenge":
                    raise RuntimeError("missing auth_challenge")
                challenge = auth_msg["payload"]["challenge"]
                token = make_auth_token(get_or_create_master_key(), challenge)
                await ws.send(json.dumps({"type": "auth_response", "payload": {"token": token}}))
                if session_id:
                    await ws.send(json.dumps({"type": "resume_session", "payload": {"session_id": session_id}}))
                await request_snapshot()
                async for raw in ws:
                    await handle_message(raw)
            except Exception as exc:
                await log_event("connection", {"detail": f"connection lost: {exc}"})
            finally:
                ws = None
                set_connection(False, "disconnected")
                update_page()
            await asyncio.sleep(2)

    async def poll_snapshot():
        ticks = 0
        while True:
            await asyncio.sleep(10)
            if ws is not None:
                try:
                    ticks += 1
                    if ticks % 3 == 0:
                        await request_snapshot()
                    else:
                        # One lightweight health read between full snapshots.
                        await ws.send(json.dumps({"type": "get_health", "payload": {}}))
                except Exception:
                    pass  # reconnect loop owns connection errors

    # top-level shell
    rebuild_nav()
    topbar = ft.Container(
        height=64, bgcolor=SURFACE, border=ft.Border.only(bottom=ft.BorderSide(1, BORDER)),
        padding=ft.Padding.symmetric(horizontal=18),
        content=ft.Row([
            ft.Container(width=28, height=28, bgcolor=MINT, border_radius=6,
                         content=ft.Icon(ft.Icons.AUTO_AWESOME_ROUNDED, size=17, color=BG),
                         alignment=ft.Alignment.CENTER),
            ft.Column([page_title, page_subtitle], spacing=0, expand=True),
            microphone_button,
            ft.Container(content=ft.Row([conn_dot, conn_text], spacing=7), padding=ft.Padding.symmetric(horizontal=10, vertical=7), bgcolor=SURFACE_2, border_radius=6),
            health_badge,
        ], spacing=10),
    )

    sidebar = ft.Container(width=214, bgcolor=SURFACE, border=ft.Border.only(right=ft.BorderSide(1, BORDER)),
                          padding=ft.Padding.symmetric(vertical=12, horizontal=8), content=nav_col)
    body = ft.Container(expand=True, padding=16, bgcolor=BG, content=content_col)
    page.add(ft.Column([topbar, ft.Row([sidebar, body], spacing=0, expand=True)], spacing=0, expand=True))
    render_current()

    search_field.on_change = lambda e: (refresh_event_list(), update_page())
    input_field.on_submit = on_input_submit

    page.run_task(connect_loop)
    page.run_task(poll_snapshot)

    print(f"=== SAM Control Deck build {DEBUG_UI_BUILD} ===")
    print(f"WebSocket: ws://127.0.0.1:{SAM_PORT} (fallback localhost/[::1])")


if __name__ == "__main__":
    ft.run(main)
