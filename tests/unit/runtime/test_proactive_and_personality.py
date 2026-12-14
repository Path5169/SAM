"""Unit tests for ProactiveIntelligenceEngine, AmbientJarvis task continuation, ResponseStyle, and speech normalization."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomy.task_engine.models import TaskRecord, TaskState
from autonomy.task_engine.sqlite_store import SQLiteTaskStore
from brain.response_style.response_style import ResponseStyle
from runtime.autonomy.ambient_jarvis import AmbientJarvis
from runtime.autonomy.proactive_engine import (
    InteractionDecision,
    ProactiveEvent,
    ProactiveIntelligenceEngine,
    ProactivePolicy,
)
from runtime.events.router import EventRouter
from runtime.voice.speech_summary import spoken_reply, spoken_sentences


def test_proactive_engine_evidence_dnd_quiet_and_dedup(tmp_path: Path):
    eng = ProactiveIntelligenceEngine(
        state_path=tmp_path / "proactive.json",
        policy=ProactivePolicy(min_interval_seconds=60.0, dedup_window_seconds=300.0),
    )

    # 1. Missing evidence -> SILENT
    no_ev = ProactiveEvent(source="test", category="task_continuation", title="T", message="M", evidence="")
    assert eng.evaluate(no_ev, now=1000.0, hour=14).decision == InteractionDecision.SILENT

    # 2. High-value event -> INITIATE_CHAT
    good = ProactiveEvent(
        source="task_engine",
        category="task_continuation",
        title="Resume",
        message="Unfinished task",
        evidence="Task t-1 in state executing",
        relevance=0.8,
    )
    res1 = eng.evaluate(good, now=1000.0, hour=14)
    assert res1.decision == InteractionDecision.INITIATE_CHAT

    # 3. Duplicate within window -> SILENT
    res2 = eng.evaluate(good, now=1100.0, hour=14)
    assert res2.decision == InteractionDecision.SILENT

    # 4. Quiet hours suppress non-urgent chat initiation -> NOTIFY_ONLY
    other = ProactiveEvent(
        source="task_engine",
        category="briefing",
        title="Evening",
        message="Summary",
        evidence="Daily summary ready",
        relevance=0.8,
        dedup_key="evening-1",
    )
    assert eng.evaluate(other, now=1200.0, hour=23).decision == InteractionDecision.NOTIFY_ONLY

    # 5. DND -> REMEMBER_ONLY
    eng.policy.do_not_disturb = True
    assert eng.evaluate(other, now=1300.0, hour=14).decision == InteractionDecision.REMEMBER_ONLY


def test_proactive_feedback_learning(tmp_path: Path):
    state_file = tmp_path / "proactive.json"
    eng = ProactiveIntelligenceEngine(state_path=state_file)
    b1 = eng.record_feedback("briefing", helpful=False)
    assert b1 < 0.0
    eng2 = ProactiveIntelligenceEngine(state_path=state_file)
    assert eng2._category_bias["briefing"] == pytest.approx(b1)


@pytest.mark.asyncio
async def test_ambient_jarvis_initiates_chat_from_persisted_tasks(tmp_path: Path):
    store = SQLiteTaskStore(db_path=tmp_path / "tasks.db")
    t_exec = TaskRecord(objective="Refactor integration OAuth", status=TaskState.EXECUTING)
    t_fail = TaskRecord(objective="Sync calendar feed", status=TaskState.FAILED, error="HTTP 401")
    store.save_task(t_exec)
    store.save_task(t_fail)

    session = SimpleNamespace(id="s-proactive", messages=[])

    class FakeSessions:
        def all(self):
            return [session]

        def get(self, sid):
            return session if sid == session.id else None

        def append_message(self, sid, msg):
            session.messages.append(msg)

    ctx = SimpleNamespace(
        router=EventRouter(),
        sessions=FakeSessions(),
        task_engine=SimpleNamespace(store=store),
        notification_engine=None,
    )
    jarvis = AmbientJarvis(ctx)
    jarvis.voice_enabled = False
    jarvis.proactive = ProactiveIntelligenceEngine(
        state_path=tmp_path / "proactive.json",
        policy=ProactivePolicy(min_interval_seconds=0.0, quiet_hours_start=0, quiet_hours_end=0),
    )

    initiated = await jarvis.check_persisted_tasks()
    assert len(initiated) == 2
    assert len(session.messages) == 2
    assert any("Refactor integration OAuth" in m.content for m in session.messages)
    assert any("Sync calendar feed" in m.content for m in session.messages)


def test_response_style_strips_generic_chatbot_closers():
    raw = "I have updated the configuration file.\n\nHow can I assist you?"
    assert ResponseStyle.sanitize_chatbot_tropes(raw) == "I have updated the configuration file."

    raw2 = "The build succeeded. Let me know if you need anything else!"
    assert ResponseStyle.sanitize_chatbot_tropes(raw2) == "The build succeeded."


def test_speech_summary_normalizes_technical_terms():
    text = "Using 42% VRAM at http://127.0.0.1:5173 with DPAPI and JSON."
    out = spoken_reply(text)
    assert "42 percent" in out
    assert "V-RAM" in out
    assert "localhost" in out
    assert "D-P-A-P-I" in out
    assert "Jason" in out
    sents = spoken_sentences("First sentence. Second sentence. Third sentence.")
    assert len(sents) == 3
