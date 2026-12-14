"""Proactive Device Event Bridge (Phase 8).

Connects mobile-originated `device_event` signals (filtered notifications,
call state, screen summaries) into SAM's existing ProactiveIntelligenceEngine
and NotificationEngine, respecting quiet hours, deduplication, and
Autonomy Policy rules.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from .proactive_engine import EventIntakeRecord, InteractionDecision, ProactiveEvent

logger = logging.getLogger("sam.runtime.device_event_bridge")

HIGH_SIGNAL_EVENT_TYPES = {
    "call_ringing": ("Incoming phone call", "high", 0.85),
    "message_notification": ("New mobile message", "normal", 0.65),
    "screen_context": ("Mobile screen context", "normal", 0.7),
    "mobile_battery_low": ("Phone battery low", "normal", 0.6),
}


async def process_device_event(context: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a mobile device_event through ProactiveIntelligenceEngine & NotificationEngine."""
    device_id = str(payload.get("device_id") or "").strip()
    event_type = str(payload.get("event_type") or "").strip()
    title = str(payload.get("title") or "").strip()
    text = str(payload.get("text") or "").strip()
    app_pkg = str(payload.get("app_package") or "").strip()
    ts = float(payload.get("timestamp") or time.time())

    label, urgency, importance = HIGH_SIGNAL_EVENT_TYPES.get(
        event_type, (f"Mobile event: {event_type}", "low", 0.35)
    )

    aj = getattr(context, "ambient_jarvis", None)
    proactive = getattr(aj, "proactive", None) if aj is not None else None
    notif_engine = getattr(context, "notification_engine", None)

    record = EventIntakeRecord(
        source=f"mobile:{device_id or 'unknown'}",
        category=event_type or "device_event",
        title=title or label,
        observed_fact=text or label,
        evidence=f"app={app_pkg}" if app_pkg else "mobile_signal",
        timestamp=ts,
        importance=importance,
        confidence=0.85,
        urgency=urgency,
        dedup_key=f"dev:{device_id}:{event_type}:{app_pkg}:{title}",
        context={"device_id": device_id, "app_package": app_pkg},
    )

    decision_val = InteractionDecision.SILENT.value
    notified = False

    if proactive is not None:
        ingested = proactive.intake.ingest(record)
        if not ingested:
            return {"accepted": False, "deduplicated": True, "decision": "silent"}
        assessment = proactive.context_engine.assess(record)
        pe_event = ProactiveEvent(
            source=record.source,
            category=record.category,
            title=record.title,
            message=record.observed_fact,
            evidence=record.evidence,
            relevance=assessment.expected_usefulness,
            urgency=record.urgency,
            dedup_key=record.dedup_key,
            metadata=record.context,
        )
        evaluation = proactive.evaluate(pe_event)
        decision = evaluation.decision
        reason = evaluation.reason
        decision_val = decision.value
        proactive.intake.mark_processed(record.event_id)

        if decision in (InteractionDecision.NOTIFY_ONLY, InteractionDecision.INITIATE_CHAT) and notif_engine is not None:
            ntf = await notif_engine.notify(
                title=record.title,
                message=record.observed_fact,
                why=f"Mobile proactive assessment ({reason})",
                source=record.source,
                category="mobile",
                priority=urgency if urgency in ("low", "normal", "high", "urgent") else "normal",
                dedup_key=record.dedup_key,
                metadata=record.context,
            )
            notified = ntf is not None
    elif notif_engine is not None and urgency in ("high", "urgent"):
        ntf = await notif_engine.notify(
            title=record.title,
            message=record.observed_fact,
            why="High-priority mobile signal",
            source=record.source,
            category="mobile",
            priority=urgency,
            dedup_key=record.dedup_key,
            metadata=record.context,
        )
        notified = ntf is not None
        decision_val = InteractionDecision.NOTIFY_ONLY.value if notified else InteractionDecision.SILENT.value

    return {
        "accepted": True,
        "deduplicated": False,
        "event_id": record.event_id,
        "decision": decision_val,
        "notified": notified,
    }
