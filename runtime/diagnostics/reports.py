"""runtime.diagnostics.reports: the spec's "Runtime Reports, Session
Reports, Voice Reports, Chat Reports, Health Reports", generated from
live runtime state (RuntimeContext) the same read-don't-duplicate way
runtime.diagnostics.health and application.composition.diagnostics both work.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from .health import application_health_summary


@dataclass(slots=True)
class RuntimeReport:
    started_at: float
    uptime_seconds: float
    active_session_count: int
    total_session_count: int
    health: dict
    cross_links_wired: int
    cross_links_skipped: int
    cross_links_deferred: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def runtime_report(context) -> RuntimeReport:
    """context: runtime.orchestrator.context.RuntimeContext. Typed as
    duck-typed `context` (not imported) to avoid a circular import --
    orchestrator imports diagnostics, not the reverse.
    """
    application = context.application
    uptime = time.time() - context.started_at
    return RuntimeReport(
        started_at=context.started_at,
        uptime_seconds=uptime,
        active_session_count=len(context.sessions.list_active()),
        total_session_count=context.sessions.count(),
        health=application_health_summary(application),
        cross_links_wired=len(application.cross_links.wired),
        cross_links_skipped=len(application.cross_links.skipped),
        cross_links_deferred=len(getattr(application.cross_links, "deferred", [])),
    )


def session_report(context, session_id: str) -> dict:
    session = context.sessions.require(session_id)
    return {
        "session": session.to_summary_dict(),
        "conversation": {
            "id": session.conversation.id,
            "title": session.conversation.title,
            "messageCount": len(session.conversation.messages),
            "createdAt": session.conversation.created_at,
            "updatedAt": session.conversation.updated_at,
        },
        "voice": session.voice.to_dict(),
    }


def chat_report(context) -> dict:
    sessions = context.sessions.list_all()
    total_messages = sum(len(s.conversation.messages) for s in sessions)
    failed_messages = sum(
        1 for s in sessions for m in s.conversation.messages if m.status.value == "failed"
    )
    return {
        "sessionCount": len(sessions),
        "totalMessages": total_messages,
        "failedMessages": failed_messages,
    }


def voice_report(context) -> dict:
    sessions = context.sessions.list_all()
    by_mode: dict[str, int] = {}
    for s in sessions:
        by_mode[s.voice.mode.value] = by_mode.get(s.voice.mode.value, 0) + 1
    engine_available = context.voice_runtime.engine.is_available() if context.voice_runtime else False
    return {
        "sessionsByMode": by_mode,
        "speechEngineAvailable": engine_available,
        "speechEngineDetail": (
            "speech engine wired and reporting available"
            if engine_available
            else "no speech engine configured -- see runtime.contracts.speech.NullSpeechEngine"
        ),
    }
