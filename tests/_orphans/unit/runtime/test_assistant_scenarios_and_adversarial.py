"""Cycle 2: Realistic Personal Assistant Scenarios & Adversarial Edge-Case Suite."""
from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.response_style.response_style import ResponseStyle
from runtime.autonomy.proactive_engine import (
    InteractionDecision,
    ProactiveEvent,
    ProactiveIntelligenceEngine,
    ProactivePolicy,
)
from runtime.chat.runtime import ChatRuntime
from runtime.events.router import EventRouter
from runtime.session.manager import SessionManager
from runtime.ui_bridge.connection import ConnectionHandler
from runtime.voice.speech_summary import spoken_reply


@pytest.mark.asyncio
async def test_image_attachment_never_leaks_prompt_or_hallucinates(monkeypatch):
    monkeypatch.setenv("SAM_VISION_MODEL", "")
    router = EventRouter()
    sessions = SessionManager()
    chat = ChatRuntime(application=SimpleNamespace(), sessions=sessions, router=router)

    sent: list[str] = []

    async def fake_send(raw: str) -> None:
        sent.append(raw)

    ctx = SimpleNamespace(
        router=router,
        sessions=sessions,
        chat=chat,
        voice_runtime=None,
        screen_awareness=None,
        application=None,
    )
    handler = ConnectionHandler(ctx, fake_send)
    png_1x1 = base64.b64encode(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    ).decode("ascii")

    await handler._handle_send_message({
        "text": "analyse the image",
        "file": {"name": "secret_screenshot_2026.png", "mime": "image/png", "data_b64": png_1x1},
    })

    msgs = handler.session.conversation.messages
    user_msgs = [m for m in msgs if m.role.value == "user"]
    asst_msgs = [m for m in msgs if m.role.value == "assistant"]
    assert user_msgs[-1].content == "analyse the image"
    assert "Use the image attachment" not in user_msgs[-1].content
    assert "no local vision model is configured" in asst_msgs[-1].content.lower()


def test_corrupted_proactive_state_recovers_cleanly(tmp_path: Path):
    bad_file = tmp_path / "proactive_state.json"
    bad_file.write_text("{corrupt json!!!", encoding="utf-8")
    eng = ProactiveIntelligenceEngine(state_path=bad_file)
    assert eng.policy.max_initiations_per_hour >= 1


def test_adversarial_burst_and_dnd_enforcement(tmp_path: Path):
    eng = ProactiveIntelligenceEngine(
        state_path=tmp_path / "proactive.json",
        policy=ProactivePolicy(min_interval_seconds=60.0, dedup_window_seconds=600.0),
    )
    ev = ProactiveEvent(
        source="monitor",
        category="system_alert",
        title="High RAM",
        message="RAM at 93%",
        evidence="psutil.virtual_memory().percent == 93.0",
        urgency="normal",
        relevance=0.85,
        dedup_key="ram-high",
    )
    decisions = [eng.evaluate(ev, now=1000.0 + i, hour=14).decision for i in range(10)]
    assert decisions[0] == InteractionDecision.INITIATE_CHAT
    assert all(d == InteractionDecision.SILENT for d in decisions[1:])

    # Urgent bypasses quiet hours, never DND
    urgent = ProactiveEvent(
        source="task_engine",
        category="task_failure",
        title="Critical failure",
        message="Task failed",
        evidence="exit_code=1",
        urgency="urgent",
        relevance=0.9,
        dedup_key="crit-1",
    )
    assert eng.evaluate(urgent, now=2000.0, hour=2).decision == InteractionDecision.INITIATE_CHAT

    eng.policy.do_not_disturb = True
    urgent2 = ProactiveEvent(
        source="task_engine",
        category="task_failure",
        title="Critical failure 2",
        message="Task failed 2",
        evidence="exit_code=2",
        urgency="urgent",
        relevance=0.9,
        dedup_key="crit-2",
    )
    assert eng.evaluate(urgent2, now=2100.0, hour=14).decision == InteractionDecision.REMEMBER_ONLY


def test_chatbot_closer_sanitization_variants():
    samples = [
        ("Deployment is ready.\n\nHow may I help you today?", "Deployment is ready."),
        ("I've checked the logs. Feel free to ask if you have any other questions!", "I've checked the logs."),
        ("Task complete. Would you like me to assist with anything else?", "Task complete."),
    ]
    for raw, expected in samples:
        assert ResponseStyle.sanitize_chatbot_tropes(raw) == expected


def test_speech_summary_handles_code_and_paths():
    reply = "Updated `C:\\Users\\PARTH\\Desktop\\SAM\\sam.py`.\n```python\nprint(1)\n```"
    spoken = spoken_reply(reply)
    assert "C:\\Users" not in spoken
    assert "print(1)" not in spoken
    assert "The code is in the chat for you to inspect, Sir." in spoken
