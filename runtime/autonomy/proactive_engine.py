"""Event-driven Proactive Intelligence Engine for SAM.

Transforms SAM from a reactive chatbot into a disciplined, evidence-backed
proactive assistant with configurable policies (quiet mode, DND, frequency
limits), deduplication, and outcome-based feedback learning.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from config.app_paths import data_root

logger = logging.getLogger("sam.runtime.proactive")


class InteractionDecision(StrEnum):
    SILENT = "silent"
    REMEMBER_ONLY = "remember_only"
    NOTIFY_ONLY = "notify_only"
    INITIATE_CHAT = "initiate_chat"


class DeliveryBehavior(StrEnum):
    """Four explicit proactive delivery modes."""
    IMMEDIATE = "immediate"
    CONTEXTUAL_NOTIFICATION = "contextual_notification"
    DEFERRED_SUGGESTION = "deferred_suggestion"
    SILENT_PREPARATION = "silent_preparation"


@dataclass
class ProactivePolicy:
    proactivity_level: int = 4  # 1=Reactive, 2=Attentive, 3=Proactive, 4=Highly Proactive, 5=Autonomous
    quiet_mode: bool = False
    focus_mode: bool = False
    do_not_disturb: bool = False
    quiet_hours_start: int = 23  # 23:00
    quiet_hours_end: int = 7     # 07:00
    interruption_sensitivity: float = 0.75  # 0.0 (minimal) to 1.0 (sensitive)
    min_interval_seconds: float = 60.0
    max_initiations_per_hour: int = 8
    dedup_window_seconds: float = 1800.0
    allow_task_continuation: bool = True
    allow_failure_alerts: bool = True
    allow_briefings: bool = True

    def in_quiet_hours(self, hour: int | None = None) -> bool:
        h = datetime.now().hour if hour is None else hour
        if self.quiet_hours_start > self.quiet_hours_end:
            return h >= self.quiet_hours_start or h < self.quiet_hours_end
        return self.quiet_hours_start <= h < self.quiet_hours_end


PROACTIVITY_PROFILES: dict[int, dict[str, Any]] = {
    1: {
        "label": "Reactive",
        "description": "Responds when you interact; suppresses unsolicited initiations and briefings.",
        "quiet_mode": True,
        "interruption_sensitivity": 0.1,
        "min_interval_seconds": 3600.0,
        "max_initiations_per_hour": 0,
        "allow_task_continuation": False,
        "allow_briefings": False,
        "poll_interval_s": 60.0,
    },
    2: {
        "label": "Attentive",
        "description": "Notices important events and delivers quiet notifications without interrupting.",
        "quiet_mode": False,
        "interruption_sensitivity": 0.3,
        "min_interval_seconds": 300.0,
        "max_initiations_per_hour": 2,
        "allow_task_continuation": False,
        "allow_briefings": True,
        "poll_interval_s": 30.0,
    },
    3: {
        "label": "Proactive",
        "description": "Suggests actions, follows up on tasks, and provides return briefings.",
        "quiet_mode": False,
        "interruption_sensitivity": 0.5,
        "min_interval_seconds": 120.0,
        "max_initiations_per_hour": 4,
        "allow_task_continuation": True,
        "allow_briefings": True,
        "poll_interval_s": 20.0,
    },
    4: {
        "label": "Highly Proactive",
        "description": "Actively monitors authorized sources and follows up on ongoing work.",
        "quiet_mode": False,
        "interruption_sensitivity": 0.75,
        "min_interval_seconds": 60.0,
        "max_initiations_per_hour": 8,
        "allow_task_continuation": True,
        "allow_briefings": True,
        "poll_interval_s": 12.0,
    },
    5: {
        "label": "Autonomous",
        "description": "Takes initiative across authorized workflows within existing permission policies.",
        "quiet_mode": False,
        "interruption_sensitivity": 0.95,
        "min_interval_seconds": 30.0,
        "max_initiations_per_hour": 12,
        "allow_task_continuation": True,
        "allow_briefings": True,
        "poll_interval_s": 8.0,
    },
}


@dataclass
class EventIntakeRecord:
    """Unified, deduplicated event intake record separating observation from interpretation."""
    source: str
    category: str
    title: str
    observed_fact: str
    evidence: str = ""
    event_id: str = field(default_factory=lambda: f"evt-{uuid.uuid4().hex[:10]}")
    timestamp: float = field(default_factory=time.time)
    project_id: str | None = None
    task_id: str | None = None
    importance: float = 0.6       # 0.0 - 1.0
    confidence: float = 0.8       # 0.0 - 1.0
    permission_scope: str = "read_only"
    context: dict[str, Any] = field(default_factory=dict)
    expires_at: float | None = None
    processed: bool = False
    dedup_key: str = ""
    urgency: str = "normal"       # "low" | "normal" | "high" | "urgent"

    def is_expired(self, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        return self.expires_at is not None and ts > self.expires_at


@dataclass
class ContextualAssessment:
    """Result of interpreting an EventIntakeRecord against project, task, and attention context."""
    event: EventIntakeRecord
    is_active_project: bool
    was_already_known: bool
    interruption_cost: float      # 0.0 (free) - 1.0 (deep focus)
    expected_usefulness: float    # 0.0 - 1.0
    probable_cause: str = ""
    prepared_artifact: dict[str, Any] | None = None
    epistemic_state: str = "verified"
    explanation: str = ""


class UnifiedEventIntake:
    """Collects, deduplicates, expires, and tracks events from authorized sources."""

    def __init__(self, dedup_window_seconds: float = 1800.0, max_events: int = 250) -> None:
        self._dedup_window = dedup_window_seconds
        self._max_events = max_events
        self._events: list[EventIntakeRecord] = []
        self._seen_keys: dict[str, float] = {}

    def ingest(self, record: EventIntakeRecord, *, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        if record.is_expired(ts):
            return False
        key = record.dedup_key or f"{record.source}:{record.category}:{record.project_id or ''}:{record.title}"
        record.dedup_key = key
        last = self._seen_keys.get(key)
        if last is not None and (ts - last) < self._dedup_window:
            return False
        self._seen_keys[key] = ts
        self._events.append(record)
        if len(self._events) > self._max_events:
            self._events = self._events[-self._max_events:]
        return True

    def pending(self, *, now: float | None = None) -> list[EventIntakeRecord]:
        ts = time.time() if now is None else now
        return [e for e in self._events if not e.processed and not e.is_expired(ts)]

    def mark_processed(self, event_id: str) -> None:
        for e in self._events:
            if e.event_id == event_id:
                e.processed = True
                break


class ContextualUnderstandingEngine:
    """Correlates isolated intake events with project memory, active tasks, and user attention."""

    def __init__(self, memory_manager: Any = None, task_engine: Any = None) -> None:
        self.memory_manager = memory_manager
        self.task_engine = task_engine

    def assess(
        self,
        event: EventIntakeRecord,
        *,
        user_busy: bool = False,
        known_issues: set[str] | None = None,
    ) -> ContextualAssessment:
        proj_info = None
        if self.memory_manager is not None and event.project_id and hasattr(self.memory_manager, "recall_project"):
            try:
                proj_info = self.memory_manager.recall_project(event.project_id)
            except Exception:
                proj_info = None

        is_active = bool(proj_info and proj_info.get("status", "active") == "active")
        if event.project_id and proj_info is None:
            is_active = bool(event.context.get("active_project", False))

        known = False
        if known_issues and event.title in known_issues:
            known = True
        elif proj_info and any(event.title.lower() in str(i).lower() for i in proj_info.get("issues", [])):
            known = bool(event.context.get("already_reported", False))

        interruption_cost = 0.8 if user_busy else 0.25
        usefulness = min(1.0, max(0.0, event.importance * event.confidence + (0.12 if is_active else 0.0)))
        if known:
            usefulness = max(0.0, usefulness - 0.35)

        probable_cause = str(event.context.get("probable_cause") or "")
        prepared: dict[str, Any] | None = None
        epistemic = "verified" if event.confidence >= 0.8 else "inferred"

        # Scenario-specific silent preparation (never mutates external state)
        if event.category == "email" and event.context.get("can_draft_reply"):
            subject = str(event.context.get("subject") or event.title)
            sender = str(event.context.get("sender") or "sender")
            prepared = {
                "kind": "email_draft",
                "to": sender,
                "subject": f"Re: {subject}",
                "body": f"Draft prepared for {sender} regarding '{subject}'. Nothing has been sent.",
                "requires_approval": True,
            }
        elif event.category in ("build_failure", "task_failure", "system_error"):
            recent_change = event.context.get("recent_change")
            if recent_change and not probable_cause:
                probable_cause = f"Correlated with recent change: {recent_change}"
                epistemic = "inferred"
            prepared = {
                "kind": "recovery_suggestion",
                "probable_cause": probable_cause or "Under investigation from logs",
                "readonly_diagnostic": True,
            }

        explanation = (
            f"Source={event.source}, active_project={is_active}, "
            f"importance={event.importance:.2f}, confidence={event.confidence:.2f}, "
            f"interruption_cost={interruption_cost:.2f}"
        )
        return ContextualAssessment(
            event=event,
            is_active_project=is_active,
            was_already_known=known,
            interruption_cost=interruption_cost,
            expected_usefulness=usefulness,
            probable_cause=probable_cause,
            prepared_artifact=prepared,
            epistemic_state=epistemic,
            explanation=explanation,
        )


@dataclass
class ProactiveEvent:
    source: str
    category: str          # "task_continuation" | "task_failure" | "approval_needed" | "system_alert" | "integration" | "briefing"
    title: str
    message: str
    evidence: str          # Traceable fact/state justifying this interaction
    urgency: str = "normal"  # "low" | "normal" | "high" | "urgent"
    relevance: float = 0.7   # 0.0 - 1.0
    dedup_key: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: f"pro-{uuid.uuid4().hex[:10]}")
    created_at: float = field(default_factory=time.time)


@dataclass
class ProactiveEvaluation:
    event: ProactiveEvent
    decision: InteractionDecision
    reason: str
    score: float
    delivery_behavior: DeliveryBehavior = DeliveryBehavior.CONTEXTUAL_NOTIFICATION
    prepared_artifact: dict[str, Any] | None = None


class ProactiveIntelligenceEngine:
    """Evaluates ambient/task/integration events and decides whether to stay silent, notify, or initiate chat."""

    def __init__(self, state_path: Path | None = None, policy: ProactivePolicy | None = None) -> None:
        base = data_root() / "data"
        base.mkdir(parents=True, exist_ok=True)
        self._state_path = state_path or (base / "proactive_state.json")
        self.policy = policy or ProactivePolicy()
        self._recent_dedup: dict[str, float] = {}
        self._initiation_times: list[float] = []
        self._category_bias: dict[str, float] = {}
        self._history: list[dict[str, Any]] = []
        self._deferred_queue: list[ProactiveEvaluation] = []
        self.intake = UnifiedEventIntake(dedup_window_seconds=self.policy.dedup_window_seconds)
        self.context_engine = ContextualUnderstandingEngine()
        self._load()

    def _load(self) -> None:
        if not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if isinstance(raw.get("category_bias"), dict):
                    self._category_bias = {
                        str(k): float(v) for k, v in raw["category_bias"].items()
                    }
                if isinstance(raw.get("policy"), dict):
                    for k, v in raw["policy"].items():
                        if hasattr(self.policy, k):
                            setattr(self.policy, k, v)
        except Exception as exc:
            logger.debug("Could not load proactive state: %r", exc)

    def _save(self) -> None:
        try:
            payload = {
                "policy": asdict(self.policy),
                "category_bias": self._category_bias,
                "updated_at": time.time(),
            }
            tmp = self._state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self._state_path)
        except Exception as exc:
            logger.debug("Could not save proactive state: %r", exc)

    def set_proactivity_level(self, level: int) -> dict[str, Any]:
        """Apply a 1..5 Proactivity Level preset and persist it."""
        clamped = max(1, min(5, int(level)))
        profile = PROACTIVITY_PROFILES[clamped]
        self.policy.proactivity_level = clamped
        self.policy.quiet_mode = profile["quiet_mode"]
        self.policy.interruption_sensitivity = profile["interruption_sensitivity"]
        self.policy.min_interval_seconds = profile["min_interval_seconds"]
        self.policy.max_initiations_per_hour = profile["max_initiations_per_hour"]
        self.policy.allow_task_continuation = profile["allow_task_continuation"]
        self.policy.allow_briefings = profile["allow_briefings"]
        self._save()
        return {"level": clamped, **profile}

    def evaluate(self, event: ProactiveEvent, *, now: float | None = None, hour: int | None = None) -> ProactiveEvaluation:
        """Run the full 7-step proactive decision pipeline."""
        ts = time.time() if now is None else now
        if not event.evidence or not event.evidence.strip():
            return ProactiveEvaluation(event, InteractionDecision.SILENT, "missing_evidence", 0.0)

        if self.policy.proactivity_level <= 1:
            if event.urgency == "urgent":
                return ProactiveEvaluation(event, InteractionDecision.NOTIFY_ONLY, "reactive_urgent_only", 0.4)
            return ProactiveEvaluation(event, InteractionDecision.SILENT, "reactive_mode", 0.0)

        # 1. Policy category toggles
        if event.category == "task_continuation" and not self.policy.allow_task_continuation:
            return ProactiveEvaluation(event, InteractionDecision.REMEMBER_ONLY, "category_disabled", 0.1)
        if event.category == "task_failure" and not self.policy.allow_failure_alerts:
            return ProactiveEvaluation(event, InteractionDecision.NOTIFY_ONLY, "failure_chat_disabled", 0.3)
        if event.category == "briefing" and not self.policy.allow_briefings:
            return ProactiveEvaluation(event, InteractionDecision.SILENT, "briefings_disabled", 0.0)

        # 2. DND / Quiet Mode / Quiet Hours
        if self.policy.do_not_disturb:
            return ProactiveEvaluation(event, InteractionDecision.REMEMBER_ONLY, "do_not_disturb", 0.1)

        if (self.policy.quiet_mode or self.policy.focus_mode or self.policy.in_quiet_hours(hour)) and event.urgency != "urgent":
            ev_def = ProactiveEvaluation(
                event,
                InteractionDecision.REMEMBER_ONLY if self.policy.focus_mode else InteractionDecision.NOTIFY_ONLY,
                "focus_mode_deferred" if self.policy.focus_mode else "quiet_hours_or_mode",
                0.35,
                delivery_behavior=DeliveryBehavior.DEFERRED_SUGGESTION if self.policy.focus_mode else DeliveryBehavior.CONTEXTUAL_NOTIFICATION,
            )
            if self.policy.focus_mode:
                self._deferred_queue.append(ev_def)
            return ev_def

        # 3. Deduplication
        dedup = event.dedup_key or f"{event.source}:{event.category}:{event.title}"
        last_seen = self._recent_dedup.get(dedup)
        if last_seen is not None and (ts - last_seen) < self.policy.dedup_window_seconds:
            return ProactiveEvaluation(event, InteractionDecision.SILENT, "deduplicated", 0.0)

        # 4. Frequency limits (urgent bypasses min_interval but still recorded)
        self._initiation_times = [t for t in self._initiation_times if ts - t < 3600.0]
        if event.urgency != "urgent":
            if self._initiation_times and (ts - self._initiation_times[-1]) < self.policy.min_interval_seconds:
                return ProactiveEvaluation(event, InteractionDecision.NOTIFY_ONLY, "min_interval_cooldown", 0.4)
            if len(self._initiation_times) >= self.policy.max_initiations_per_hour:
                return ProactiveEvaluation(event, InteractionDecision.NOTIFY_ONLY, "hourly_limit_reached", 0.3)

        # 5. Relevance + learned user preference bias
        urgency_boost = {"low": -0.15, "normal": 0.0, "high": 0.18, "urgent": 0.35}.get(event.urgency, 0.0)
        bias = self._category_bias.get(event.category, 0.0)
        score = max(0.0, min(1.0, event.relevance + urgency_boost + bias))

        chat_threshold = max(0.42, min(0.75, 0.62 - (self.policy.interruption_sensitivity - 0.5) * 0.28))
        if score < 0.35:
            return ProactiveEvaluation(event, InteractionDecision.SILENT, "low_relevance", score)
        if score < chat_threshold and event.urgency not in ("high", "urgent"):
            self._recent_dedup[dedup] = ts
            return ProactiveEvaluation(event, InteractionDecision.NOTIFY_ONLY, "notify_threshold", score)

        # 6. Approved to initiate conversation
        self._recent_dedup[dedup] = ts
        self._initiation_times.append(ts)
        self._history.append({
            "id": event.id,
            "category": event.category,
            "title": event.title,
            "score": round(score, 3),
            "timestamp": ts,
        })
        if len(self._history) > 100:
            self._history = self._history[-100:]
        return ProactiveEvaluation(
            event,
            InteractionDecision.INITIATE_CHAT,
            "high_value_proactive",
            score,
            delivery_behavior=DeliveryBehavior.IMMEDIATE,
        )

    def evaluate_intake(
        self,
        record: EventIntakeRecord,
        *,
        user_busy: bool = False,
        now: float | None = None,
        hour: int | None = None,
    ) -> ProactiveEvaluation:
        """Full proactive pipeline: UnifiedEventIntake -> ContextualUnderstanding -> Decision."""
        ts = time.time() if now is None else now
        accepted = self.intake.ingest(record, now=ts)
        if not accepted:
            pe_dup = ProactiveEvent(
                source=record.source,
                category=record.category,
                title=record.title,
                message=record.observed_fact,
                evidence=record.evidence,
                urgency=record.urgency,
                relevance=record.importance,
                dedup_key=record.dedup_key,
                metadata=dict(record.context),
            )
            return ProactiveEvaluation(
                pe_dup,
                InteractionDecision.SILENT,
                "intake_dedup_or_expired",
                0.0,
                delivery_behavior=DeliveryBehavior.SILENT_PREPARATION,
            )

        assessment = self.context_engine.assess(record, user_busy=user_busy)
        pe = ProactiveEvent(
            source=record.source,
            category=record.category,
            title=record.title,
            message=record.observed_fact,
            evidence=record.evidence or record.observed_fact,
            urgency=record.urgency,
            relevance=assessment.expected_usefulness,
            dedup_key=record.dedup_key,
            metadata={
                **record.context,
                "project_id": record.project_id,
                "task_id": record.task_id,
                "epistemic_state": assessment.epistemic_state,
                "explanation": assessment.explanation,
            },
        )
        ev = self.evaluate(pe, now=ts, hour=hour)
        ev.prepared_artifact = assessment.prepared_artifact
        if assessment.prepared_artifact is not None and ev.decision == InteractionDecision.SILENT:
            ev.decision = InteractionDecision.REMEMBER_ONLY
            ev.delivery_behavior = DeliveryBehavior.SILENT_PREPARATION
        elif user_busy and ev.decision == InteractionDecision.INITIATE_CHAT and record.urgency != "urgent":
            ev.decision = InteractionDecision.REMEMBER_ONLY
            ev.reason = "deferred_while_user_busy"
            ev.delivery_behavior = DeliveryBehavior.DEFERRED_SUGGESTION
            self._deferred_queue.append(ev)
        self.intake.mark_processed(record.event_id)
        return ev

    def pop_deferred_suggestions(self) -> list[ProactiveEvaluation]:
        """Return and clear suggestions deferred during focus/busy periods."""
        items = list(self._deferred_queue)
        self._deferred_queue.clear()
        return items

    def generate_return_briefing(
        self,
        away_seconds: float,
        developments: list[dict[str, Any]] | None = None,
    ) -> str:
        """Produce a concise executive summary when the user returns after being away."""
        mins = max(1, int(away_seconds // 60))
        high_signal = [
            d for d in (developments or [])
            if float(d.get("importance", 0.5)) >= 0.65 or d.get("urgency") in ("high", "urgent")
        ]
        deferred = self.pop_deferred_suggestions()
        lines: list[str] = []
        if not high_signal and not deferred:
            return f"Welcome back, Sir. Nothing urgent occurred while you were away ({mins}m)."
        lines.append(f"Welcome back, Sir. Executive summary from the last {mins}m:")
        for item in high_signal[:4]:
            lines.append(f"- {item.get('title', 'Update')}: {item.get('summary', '')}")
        for d in deferred[:3]:
            lines.append(f"- Deferred: {d.event.title} ({d.reason})")
        return "\n".join(lines)

    def record_feedback(self, category: str, *, helpful: bool) -> float:
        """Adjust category preference bias from user engagement or dismissal."""
        cur = self._category_bias.get(category, 0.0)
        delta = 0.06 if helpful else -0.08
        updated = max(-0.35, min(0.25, cur + delta))
        self._category_bias[category] = updated
        self._save()
        return updated

    def summary(self) -> dict[str, Any]:
        return {
            "quiet_mode": self.policy.quiet_mode,
            "do_not_disturb": self.policy.do_not_disturb,
            "in_quiet_hours": self.policy.in_quiet_hours(),
            "initiations_last_hour": len(self._initiation_times),
            "max_initiations_per_hour": self.policy.max_initiations_per_hour,
            "category_bias": dict(self._category_bias),
            "recent_initiations": list(self._history[-5:]),
        }
