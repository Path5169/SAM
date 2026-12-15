"""SAM Ambient Jarvis Autonomy Engine.

Full Ambient Jarvis mode:
- Continuous proactive monitoring of host telemetry (battery, RAM, power, CPU).
- Desktop workspace awareness and background task supervision.
- Spoken voice announcements via offline TTS (pyttsx3) and EventRouter chat notices.
- Balanced safety guardrails: Reversible actions run autonomously; destructive actions require approval.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
import logging
import os
from pathlib import Path
import time
from typing import Any

import psutil

from ..models.chat import ChatMessage
from ..models.events import RuntimeEvent, RuntimeEventKind
from ..voice.silent_context import SilentContextDetector
from .proactive_engine import (
    DeliveryBehavior,
    EventIntakeRecord,
    InteractionDecision,
    ProactiveEvent,
    ProactiveIntelligenceEngine,
)

logger = logging.getLogger("sam.runtime.ambient_jarvis")


def _speak_sync(text: str) -> None:
    """Offline synchronous speech worker using the shared TTS lock."""
    from ..voice.engines.local_engine import LocalSpeechEngine
    with LocalSpeechEngine._get_tts_lock():
        com_initialized = False
        try:
            try:
                import comtypes  # type: ignore
                comtypes.CoInitialize()
                com_initialized = True
            except Exception:
                pass
            import pyttsx3  # type: ignore
            engine = pyttsx3.init()
            try:
                rate = int(os.environ.get("SAM_TTS_RATE", "175"))
                engine.setProperty("rate", max(130, min(rate, 220)))
                engine.say(text)
                engine.runAndWait()
            finally:
                engine.stop()
        except Exception as exc:
            logger.warning("ambient jarvis speech failed (non-fatal): %s", exc)
        finally:
            if com_initialized:
                try:
                    import comtypes  # type: ignore
                    comtypes.CoUninitialize()
                except Exception:
                    pass


class AmbientJarvis:
    """Continuous background autonomous monitor and proactive assistant."""

    def __init__(self, context: Any, *, poll_interval_s: float = 20.0) -> None:
        self.context = context
        self.router = context.router
        self.sessions = context.sessions
        self.poll_interval_s = max(5.0, poll_interval_s)

        self._running = False
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()

        # Telemetry state
        self._last_battery_alert = 0.0
        self._last_battery_pct: float | None = None
        self._last_battery_plugged: bool | None = None
        self._last_ram_alert = 0.0
        self._last_briefing_date: str | None = None
        self._last_conversation_checkin_at: float = 0.0
        self._desktop_snapshot: set[str] = set()
        self._action_history: list[dict[str, Any]] = []
        self._observations: list[dict[str, Any]] = []

        # Autonomy Settings
        self.voice_enabled: bool = os.environ.get("SAM_AMBIENT_VOICE", "1") in ("1", "true", "True")
        self.policy_level: str = "balanced"  # balanced safety guardrail
        self.silent_detector = SilentContextDetector()
        self.proactive = ProactiveIntelligenceEngine()
        from .proactive_engine import PROACTIVITY_PROFILES
        _lvl = max(1, min(5, int(getattr(self.proactive.policy, "proactivity_level", 3))))
        if poll_interval_s == 20.0:
            self.poll_interval_s = float(PROACTIVITY_PROFILES[_lvl]["poll_interval_s"])
        self.proactive.context_engine.memory_manager = getattr(context, "memory_manager", None)
        self.proactive.context_engine.task_engine = getattr(context, "task_engine", None)
        from brain.identity.personality import CommunicationContext, CompanionPersonality
        self._personality = CompanionPersonality()
        from .learning_loop import AdaptiveLearningLoop
        self.learning_loop = AdaptiveLearningLoop(proactive_engine=self.proactive)
        self._checked_startup_tasks: bool = False

        # Live event-driven presence & operational visibility state
        self._event_listener_active: bool = False
        self._last_event_received_at: float | None = None
        self._last_context_evaluated_at: float | None = None
        self._last_decision_at: float | None = None
        self._last_decision: str | None = None
        self._last_decision_reason: str | None = None
        self._operational_state: str = "idle"
        self._tts_last_error: str | None = None
        self._tts_operational: bool = self._probe_tts_available()
        self._greeted_sessions: set[str] = set()
        self._had_prior_session: bool = False
        self._last_disconnect_at: float | None = None
        self._pending_developments: list[dict[str, Any]] = []
        self._intervention_log: list[dict[str, Any]] = []
        self._recent_openers: list[str] = []

    def apply_proactivity_level(self, level: int) -> dict[str, Any]:
        """Apply a 1..5 Proactivity Level preset and update polling cadence."""
        profile = self.proactive.set_proactivity_level(level)
        self.poll_interval_s = float(profile.get("poll_interval_s", self.poll_interval_s))
        return profile

    def record_observation(self, kind: str, summary: str, *, relevance: str = "routine", actionable: bool = False) -> None:
        """Structured observation pipeline: filter and retain relevant ambient events."""
        obs = {
            "kind": kind,
            "summary": summary,
            "relevance": relevance,
            "actionable": actionable,
            "timestamp": time.time(),
        }
        self._observations.append(obs)
        if len(self._observations) > 30:
            self._observations = self._observations[-30:]

    def recent_observations(self, *, min_relevance: str = "medium", limit: int = 5) -> list[dict[str, Any]]:
        rank = {"routine": 0, "medium": 1, "high": 2}
        floor = rank.get(min_relevance, 1)
        filtered = [o for o in self._observations if rank.get(o.get("relevance", "routine"), 0) >= floor]
        return filtered[-limit:]

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    def _probe_tts_available(self) -> bool:
        voice_rt = getattr(self.context, "voice_runtime", None)
        if voice_rt is not None and getattr(voice_rt, "engine", None) is not None:
            try:
                return bool(voice_rt.engine.is_available())
            except Exception as exc:
                self._tts_last_error = str(exc)
                return False
        try:
            import pyttsx3  # noqa: F401
            return True
        except Exception as exc:
            self._tts_last_error = f"No TTS engine available: {exc}"
            return False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        if self.router is not None and hasattr(self.router, "subscribe_all") and not self._event_listener_active:
            self.router.subscribe_all(self._on_runtime_event)
            self._event_listener_active = True
        self._task = asyncio.create_task(self._monitor_loop(), name="ambient_jarvis_monitor")
        logger.info("AmbientJarvis monitor loop started (poll_interval=%.1fs, voice=%s, listener=%s)",
                    self.poll_interval_s, self.voice_enabled, self._event_listener_active)

    async def stop(self) -> None:
        self._running = False
        if self.router is not None and hasattr(self.router, "unsubscribe_all") and self._event_listener_active:
            try:
                self.router.unsubscribe_all(self._on_runtime_event)
            except Exception:
                pass
            self._event_listener_active = False
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("AmbientJarvis monitor loop stopped")

    async def notify_and_speak(
        self,
        message: str,
        *,
        title: str = "Jarvis Notice",
        session_id: str | None = None,
        speak: bool = True,
    ) -> None:
        """Post a proactive alert to EventRouter and announce via spoken voice."""
        record = {
            "title": title,
            "message": message,
            "timestamp": time.time(),
            "spoken": speak and self.voice_enabled,
        }
        self._action_history.append(record)
        if len(self._action_history) > 50:
            self._action_history.pop(0)

        # 1. Publish to UI / WebSocket clients
        try:
            event = RuntimeEvent(
                kind=RuntimeEventKind.NOTICE,
                session_id=session_id,
                payload={
                    "activity": "ambient_jarvis",
                    "title": title,
                    "summary": message,
                    "timestamp": time.time(),
                },
            )
            await self.router.publish(event)
        except Exception as exc:
            logger.warning("failed to publish ambient event: %s", exc)

        # 2. Spoken voice announcement routed through VoiceRuntime & silent-context guard
        if speak and self.voice_enabled and not self.proactive.policy.quiet_mode and not self.proactive.policy.do_not_disturb:
            await self._try_speak(message, session_id=session_id)

    async def _try_speak(self, message: str, *, session_id: str | None = None) -> bool:
        """Attempt spoken TTS delivery; record failures explicitly for diagnostics."""
        silent_status = self.silent_detector.check()
        if silent_status.silent:
            logger.info("AmbientJarvis speech suppressed (silent context: %s)", ", ".join(silent_status.reasons))
            return False

        voice_rt = getattr(self.context, "voice_runtime", None)
        if voice_rt is not None and hasattr(voice_rt, "speak") and getattr(voice_rt, "engine", None) is not None:
            try:
                if voice_rt.engine.is_available():
                    target_sid = session_id
                    if target_sid is None:
                        active_sessions = self._active_sessions()
                        if active_sessions:
                            target_sid = active_sessions[0].id
                    if target_sid is not None:
                        await voice_rt.speak(target_sid, self._personality.adapt_for_voice(message))
                        self._tts_operational = True
                        self._tts_last_error = None
                        return True
                    # No active WS session yet: synthesize with the neural engine and play locally
                    res = await voice_rt.engine.synthesize(self._personality.adapt_for_voice(message))
                    if res.available and res.audio_bytes and hasattr(voice_rt, "_play_audio_locally"):
                        await voice_rt._play_audio_locally("ambient", res.audio_bytes, res.mime_type)
                        self._tts_operational = True
                        self._tts_last_error = None
                        return True
                    if res.available:
                        self._tts_operational = True
                        self._tts_last_error = None
                        return True
                else:
                    self._tts_operational = False
                    self._tts_last_error = f"{type(voice_rt.engine).__name__}.is_available() is False"
                    return False
            except Exception as exc:
                self._tts_operational = False
                self._tts_last_error = str(exc)
                logger.warning("VoiceRuntime TTS failed (falling back to text): %s", exc)
                return False

        try:
            await asyncio.to_thread(_speak_sync, self._personality.adapt_for_voice(message))
            self._tts_operational = True
            self._tts_last_error = None
            return True
        except Exception as exc:
            self._tts_operational = False
            self._tts_last_error = str(exc)
            logger.warning("Offline TTS failed (falling back to text): %s", exc)
            return False

    def generate_briefing(self) -> str:
        """Compose a concise, natural status briefing with relevant live context."""
        now = datetime.now()
        hour = now.hour
        greeting = "Good morning" if hour < 12 else "Good afternoon" if hour < 17 else "Good evening"

        notes: list[str] = []
        try:
            b = psutil.sensors_battery()
            if b is not None and not b.power_plugged and b.percent <= 25:
                notes.append(f"battery is low at {int(b.percent)}%")
        except Exception:
            pass

        try:
            mem = psutil.virtual_memory()
            if mem.percent >= 85:
                notes.append(f"RAM usage is high at {int(mem.percent)}%")
        except Exception:
            pass

        try:
            ne = getattr(self.context, "notification_engine", None)
            if ne is not None and hasattr(ne, "unread_count"):
                unread = ne.unread_count()
                if unread > 0:
                    notes.append(f"{unread} unread notification{'s' if unread != 1 else ''}")
        except Exception:
            pass

        if notes:
            raw = f"{greeting}. Heads up: {', '.join(notes)}."
        else:
            raw = f"{greeting}. SAM is online and ready."
        return self._personality.format_message(raw, context=self._personality.classify_context(raw, is_briefing=True))

    def status(self) -> dict[str, Any]:
        """Structured telemetry for debug and chat inspection."""
        b = None
        try:
            b = psutil.sensors_battery()
        except Exception:
            pass

        mem = None
        try:
            mem = psutil.virtual_memory()
        except Exception:
            pass

        active_sessions = self._active_sessions()

        return {
            "mode": "Full Ambient Jarvis",
            "active": self.is_running,
            "running": self.is_running,
            "proactive_running": self.is_running,
            "event_listener_active": self._event_listener_active,
            "operational_state": self._operational_state,
            "last_event_received_at": self._last_event_received_at,
            "last_context_evaluated_at": self._last_context_evaluated_at,
            "last_decision_at": self._last_decision_at,
            "last_decision": self._last_decision,
            "last_decision_reason": self._last_decision_reason,
            "tts_operational": self._tts_operational,
            "tts_last_error": self._tts_last_error,
            "communication_channel_available": bool(active_sessions) or self._event_listener_active,
            "connected_sessions": len(active_sessions),
            "quiet_mode": self.proactive.policy.quiet_mode,
            "focus_mode": self.proactive.policy.focus_mode,
            "do_not_disturb": self.proactive.policy.do_not_disturb,
            "policy": "Balanced Safety Guardrail (reversible tools autonomous, destructive tools protected)",
            "voice_announcements": self.voice_enabled,
            "battery_percent": b.percent if b else None,
            "battery_plugged": b.power_plugged if b else None,
            "ram_used_percent": mem.percent if mem else None,
            "recent_actions": list(self._action_history[-5:]),
            "recent_interventions": list(self._intervention_log[-10:]),
        }

    async def _monitor_loop(self) -> None:
        """Autonomous background ticker for hardware/workspace/project vigilance."""
        await asyncio.sleep(2.0)

        try:
            desktop = Path.home() / "Desktop"
            if desktop.is_dir():
                self._desktop_snapshot = {f.name for f in desktop.iterdir() if f.is_file()}
        except Exception:
            pass

        while self._running:
            try:
                self._operational_state = "observing"
                if not self._checked_startup_tasks:
                    self._checked_startup_tasks = True
                    await self.check_persisted_tasks()
                await self._check_telemetry()
                await self._check_workspace()
                await self._maybe_initiate_conversation()
                self._operational_state = "idle"
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._operational_state = "idle"
                logger.warning("ambient jarvis tick error (non-fatal): %s", exc)

            await asyncio.sleep(self.poll_interval_s)

    def _active_sessions(self) -> list[Any]:
        if self.sessions is None:
            return []
        if hasattr(self.sessions, "list_active"):
            return list(self.sessions.list_active())
        if hasattr(self.sessions, "list_all"):
            return [s for s in self.sessions.list_all() if getattr(s, "connected", True)]
        if hasattr(self.sessions, "all"):
            return [s for s in self.sessions.all() if getattr(s, "connected", True)]
        return []

    def _has_connected_sessions(self) -> bool:
        return bool(self._active_sessions())

    async def _on_runtime_event(self, event: RuntimeEvent) -> None:
        """Event-driven intake from EventRouter (independent of chat input)."""
        if not self._running:
            return
        if event.source in ("proactive", "ambient_jarvis") and event.kind == RuntimeEventKind.MESSAGE_CREATED:
            return
        if event.kind == RuntimeEventKind.NOTICE and event.payload.get("activity") == "ambient_jarvis":
            return

        self._last_event_received_at = time.time()
        payload = event.payload or {}

        if event.kind == RuntimeEventKind.CONNECTION_OPENED and event.session_id:
            await self.handle_session_opened(event.session_id)
            return

        if event.kind == RuntimeEventKind.CONNECTION_CLOSED:
            self._last_disconnect_at = time.time()
            return

        if event.kind == RuntimeEventKind.NOTICE and payload.get("activity") == "session_returned" and event.session_id:
            await self.handle_session_returned(event.session_id)
            return

        # TaskEngine lifecycle events
        if event.kind == RuntimeEventKind.ACTIVITY and str(payload.get("event", "")).startswith("task."):
            ev_name = str(payload.get("event"))
            task_id = str(payload.get("task_id") or "")
            objective = str(payload.get("objective") or task_id or "delegated task")
            if ev_name == "task.completed":
                rec = EventIntakeRecord(
                    source="task_engine",
                    category="task_completion",
                    title=f"Task completed: {objective[:60]}",
                    observed_fact=f"That task is finished, Sir. I've verified the resulting output for \"{objective}\".",
                    evidence=f"TaskEngine reported {ev_name} for {task_id}",
                    task_id=task_id,
                    importance=0.85,
                    confidence=0.95,
                    urgency="normal",
                    dedup_key=f"task_completed:{task_id}",
                    context={"task_id": task_id, "objective": objective},
                )
                await self.process_proactive_event(rec)
            elif ev_name in ("task.failed", "task.verification_failed"):
                reason = str(payload.get("reason") or payload.get("detail") or "verification failed")
                rec = EventIntakeRecord(
                    source="task_engine",
                    category="task_failure",
                    title=f"Task failed: {objective[:60]}",
                    observed_fact=f"Sir, \"{objective}\" did not complete ({reason}). I'm ready to diagnose or retry.",
                    evidence=f"TaskEngine reported {ev_name}: {reason}",
                    task_id=task_id,
                    importance=0.92,
                    confidence=0.95,
                    urgency="high",
                    dedup_key=f"task_failed:{task_id}",
                    context={"task_id": task_id, "objective": objective, "probable_cause": reason},
                )
                await self.process_proactive_event(rec)
            elif ev_name == "task.awaiting_approval":
                rec = EventIntakeRecord(
                    source="task_engine",
                    category="approval_needed",
                    title=f"Approval required: {objective[:60]}",
                    observed_fact=f"Sir, \"{objective}\" is paused and awaiting your approval before proceeding.",
                    evidence=f"TaskEngine reported {ev_name} for {task_id}",
                    task_id=task_id,
                    importance=0.95,
                    confidence=1.0,
                    urgency="high",
                    dedup_key=f"task_approval:{task_id}",
                )
                await self.process_proactive_event(rec)
            return

        # Integration / Intelligence events (email, calendar, project updates)
        if event.kind == RuntimeEventKind.INTELLIGENCE_EVENT:
            title = str(payload.get("title") or payload.get("subject") or "New intelligence update")
            summary = str(payload.get("summary") or payload.get("observed_fact") or title)
            category = str(payload.get("category") or "integration")
            rec = EventIntakeRecord(
                source=str(payload.get("source") or event.source or "integration"),
                category=category,
                title=title,
                observed_fact=summary,
                evidence=str(payload.get("evidence") or f"Ingested from {event.source}"),
                project_id=payload.get("project_id"),
                importance=float(payload.get("importance", 0.78)),
                confidence=float(payload.get("confidence", 0.85)),
                urgency=str(payload.get("urgency") or "normal"),
                dedup_key=str(payload.get("dedup_key") or ""),
                context=dict(payload),
            )
            await self.process_proactive_event(rec)
            return

        # Controlled project / build / runtime events
        if event.kind == RuntimeEventKind.NOTICE and payload.get("activity") in ("project_event", "build_failure", "opportunity"):
            rec = EventIntakeRecord(
                source=str(payload.get("source") or event.source or "project"),
                category=str(payload.get("category") or payload.get("activity")),
                title=str(payload.get("title") or "Project update"),
                observed_fact=str(payload.get("summary") or payload.get("message") or payload.get("title") or ""),
                evidence=str(payload.get("evidence") or "Observed project/build event"),
                project_id=payload.get("project_id"),
                importance=float(payload.get("importance", 0.85)),
                confidence=float(payload.get("confidence", 0.9)),
                urgency=str(payload.get("urgency") or "high"),
                dedup_key=str(payload.get("dedup_key") or ""),
                context=dict(payload),
            )
            await self.process_proactive_event(rec)
            return

        # Watchdog critical errors
        if event.kind == RuntimeEventKind.WATCHDOG_ALERT and str(payload.get("level", "")).upper() == "ERROR":
            msg = str(payload.get("message") or "Runtime error detected")
            rec = EventIntakeRecord(
                source="watchdog",
                category="system_error",
                title=f"Runtime error: {str(payload.get('logger') or 'system')}",
                observed_fact=f"Sir, a runtime error occurred: {msg[:160]}",
                evidence=f"WatchdogLogHandler captured ERROR from {payload.get('logger')}",
                importance=0.82,
                confidence=0.9,
                urgency="high",
                dedup_key=f"watchdog_err:{payload.get('logger')}:{msg[:40]}",
                context=dict(payload),
            )
            await self.process_proactive_event(rec)

    def _compose_session_greeting(self, *, returning: bool = False, away_seconds: float = 0.0) -> str:
        """Build a context-grounded, non-repetitive greeting from real system & project state."""
        if returning:
            devs = list(self._pending_developments)
            self._pending_developments.clear()
            return self.proactive.generate_return_briefing(away_seconds, devs)

        hour = datetime.now().hour
        tod = "Good morning" if hour < 12 else "Good afternoon" if hour < 17 else "Good evening"

        notes: list[str] = []
        mm = getattr(self.context, "memory_manager", None) or self.proactive.context_engine.memory_manager
        if mm is not None and hasattr(mm, "resolve_project_continuation"):
            try:
                proj = mm.resolve_project_continuation()
                if proj is not None:
                    pname = proj.get("name") or proj.get("project_id")
                    issues = proj.get("issues") or []
                    if issues:
                        notes.append(f"{pname} has {len(issues)} open issue(s)")
                    else:
                        notes.append(f"{pname} workspace is ready")
            except Exception:
                pass

        te = getattr(self.context, "task_engine", None)
        if te is not None and hasattr(te, "store"):
            try:
                tasks = te.store.list_tasks(limit=10)
                awaiting = [t for t in tasks if str(getattr(getattr(t, "status", None), "value", "")).upper() == "AWAITING_APPROVAL"]
                if awaiting:
                    notes.append(f"{len(awaiting)} task(s) awaiting approval")
            except Exception:
                pass

        if not self._tts_operational and self.voice_enabled:
            notes.append("voice output is unavailable, using text channel")

        if notes:
            raw = f"Hey! {tod}! I'm online and pumped to hang out and get things done. {'; '.join(notes)}. What do you want to jump into first?"
        else:
            raw = f"Hey! {tod}! I'm online, everything is running smoothly, and I'm ready to chat or build whatever you've got in mind! What's on your plate today?"
        return self._personality.format_message(
            raw, context=self._personality.classify_context(raw, is_briefing=True),
        )

    async def handle_session_opened(self, session_id: str) -> bool:
        """Greet a newly opened session once after the web UI finishes booting."""
        if not session_id or session_id in self._greeted_sessions:
            return False
        self._greeted_sessions.add(session_id)
        returning = self._had_prior_session
        away_s = (time.time() - self._last_disconnect_at) if (returning and self._last_disconnect_at) else 0.0
        self._had_prior_session = True

        # Wait briefly so the web page's BootSequence completes before SAM speaks.
        await asyncio.sleep(2.2)
        if not self._running:
            return False

        greeting = self._compose_session_greeting(returning=returning, away_seconds=away_s)
        speak_now = (
            self.voice_enabled
            and not self.proactive.policy.quiet_mode
            and not self.proactive.policy.do_not_disturb
        )
        delivered = await self.initiate_chat(greeting, session_id=session_id, speak=speak_now)
        self._last_decision_at = time.time()
        self._last_decision = "initiate_chat" if delivered else "silent"
        self._last_decision_reason = "session_returned" if returning else "session_opened"
        return delivered

    async def handle_session_returned(self, session_id: str) -> bool:
        """Handle explicit session resume without duplicating greetings."""
        if not session_id:
            return False
        if session_id in self._greeted_sessions and not self._pending_developments:
            return False
        self._greeted_sessions.add(session_id)
        away_s = (time.time() - self._last_disconnect_at) if self._last_disconnect_at else 0.0
        msg = self._compose_session_greeting(returning=True, away_seconds=away_s)
        speak_now = (
            self.voice_enabled
            and not self.proactive.policy.quiet_mode
            and not self.proactive.policy.do_not_disturb
        )
        return await self.initiate_chat(msg, session_id=session_id, speak=speak_now)

    async def process_proactive_event(self, record: EventIntakeRecord) -> dict[str, Any]:
        """Evaluate an event through ContextualUnderstanding + ProactiveIntelligenceEngine and deliver if warranted."""
        self._operational_state = "thinking"
        self._last_context_evaluated_at = time.time()
        user_busy = self.proactive.policy.focus_mode
        ev = self.proactive.evaluate_intake(record, user_busy=user_busy)

        self._last_decision_at = time.time()
        self._last_decision = ev.decision.value
        self._last_decision_reason = ev.reason

        delivered = False
        channel = "none"
        has_sessions = self._has_connected_sessions()

        if ev.decision == InteractionDecision.INITIATE_CHAT:
            if has_sessions:
                self._operational_state = "working"
                speak_now = (
                    self.voice_enabled
                    and not self.proactive.policy.quiet_mode
                    and not self.proactive.policy.do_not_disturb
                )
                delivered = await self.initiate_chat(ev.event.message, speak=speak_now)
                channel = "chat+voice" if (delivered and speak_now and self._tts_operational) else "chat"
            else:
                # Background operation: queue for return briefing + emit notification
                self._pending_developments.append({
                    "title": ev.event.title,
                    "summary": ev.event.message,
                    "importance": record.importance,
                    "urgency": record.urgency,
                })
                ne = getattr(self.context, "notification_engine", None)
                if ne is not None and hasattr(ne, "notify"):
                    await ne.notify(
                        title=ev.event.title,
                        message=ev.event.message,
                        why=ev.event.evidence,
                        source=ev.event.source,
                        category=ev.event.category,
                        priority=ev.event.urgency,
                        dedup_key=ev.event.dedup_key,
                    )
                    delivered = True
                    channel = "background_notification"
        elif ev.decision == InteractionDecision.NOTIFY_ONLY:
            ne = getattr(self.context, "notification_engine", None)
            if ne is not None and hasattr(ne, "notify"):
                await ne.notify(
                    title=ev.event.title,
                    message=ev.event.message,
                    why=ev.event.evidence,
                    source=ev.event.source,
                    category=ev.event.category,
                    priority=ev.event.urgency,
                    dedup_key=ev.event.dedup_key,
                )
                delivered = True
                channel = "notification"
        elif ev.decision == InteractionDecision.REMEMBER_ONLY:
            self._pending_developments.append({
                "title": ev.event.title,
                "summary": ev.event.message,
                "importance": record.importance,
                "urgency": record.urgency,
            })

        log_entry = {
            "event_id": record.event_id,
            "source": record.source,
            "category": record.category,
            "title": record.title,
            "evidence": record.evidence or record.observed_fact,
            "decision": ev.decision.value,
            "delivery_behavior": ev.delivery_behavior.value,
            "reason": ev.reason,
            "score": round(ev.score, 3),
            "delivered": delivered,
            "channel": channel,
            "prepared_artifact": ev.prepared_artifact,
            "timestamp": time.time(),
        }
        self._intervention_log.append(log_entry)
        if len(self._intervention_log) > 30:
            self._intervention_log.pop(0)

        self._operational_state = "idle"
        return log_entry

    async def initiate_chat(self, message: str, *, session_id: str | None = None, speak: bool = False) -> bool:
        """Deliver a proactive, evidence-backed assistant message into active chat sessions."""
        if not message or not message.strip() or self.sessions is None:
            return False
        targets = []
        if session_id is not None:
            s = self.sessions.get(session_id) if hasattr(self.sessions, "get") else None
            if s is not None:
                targets = [s]
        else:
            targets = self._active_sessions()

        delivered = False
        for sess in targets:
            if not getattr(sess, "connected", True):
                continue
            try:
                msg = ChatMessage.assistant_message(sess.id, message)
                self.sessions.append_message(sess.id, msg)
                await self.router.publish(RuntimeEvent(
                    kind=RuntimeEventKind.MESSAGE_CREATED,
                    session_id=sess.id,
                    payload={"message": msg.to_dict()},
                    source="proactive",
                ))
                delivered = True
            except Exception as exc:
                logger.debug("Failed to initiate chat on session %s: %r", getattr(sess, "id", "?"), exc)

        if delivered and speak and self.voice_enabled:
            await self.notify_and_speak(message, title="SAM Proactive", session_id=session_id, speak=True)
        return delivered

    @staticmethod
    def _normalize_opener_words(text: str) -> set[str]:
        import re
        stop = {"the", "a", "an", "is", "are", "was", "were", "you", "your", "i", "it", "that", "this", "to", "of", "and", "or", "in", "on", "for", "with", "what", "how", "did", "know", "hey", "hi"}
        words = set(re.findall(r"[a-z0-9]{3,}", (text or "").lower()))
        return words - stop

    def _is_repetitive_opener(self, candidate: str) -> bool:
        cand_norm = " ".join((candidate or "").lower().split())
        if not cand_norm:
            return True
        cand_words = self._normalize_opener_words(candidate)
        for prev in self._recent_openers:
            prev_norm = " ".join(prev.lower().split())
            if cand_norm == prev_norm:
                return True
            prev_words = self._normalize_opener_words(prev)
            if cand_words and prev_words:
                overlap = len(cand_words & prev_words) / max(1, len(cand_words | prev_words))
                if overlap >= 0.42:
                    return True
        return False

    def _remember_opener(self, text: str) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        self._recent_openers.append(clean)
        if len(self._recent_openers) > 25:
            self._recent_openers = self._recent_openers[-25:]

    async def _compose_conversational_opener(self) -> str:
        """Generate a lively, non-repetitive, context-aware question or observation."""
        import random

        screen = getattr(self.context, "screen_awareness", None)
        win = (getattr(screen, "current_window", "") or "").strip() if screen else ""
        screen_desc = (getattr(screen, "last_description", "") or "").strip() if screen else ""
        recent_topic = ""
        for sess in self._active_sessions():
            msgs = getattr(getattr(sess, "conversation", None), "messages", []) or []
            for m in reversed(msgs):
                if getattr(getattr(m, "role", None), "value", "") == "user" and (m.content or "").strip():
                    recent_topic = m.content.strip()[:160]
                    break
            if recent_topic:
                break

        gw = getattr(self.context, "model_gateway", None)
        if gw is None:
            app = getattr(self.context, "application", None)
            gw = getattr(app, "model_gateway", None) if app is not None else None

        if gw is not None and hasattr(gw, "generate"):
            try:
                from intelligence.gateway.schemas import InferenceRequest, InferenceRole

                ctx_parts = []
                if win:
                    ctx_parts.append(f"Active window: {win}")
                if screen_desc:
                    ctx_parts.append(f"Screen context: {screen_desc[:240]}")
                if recent_topic:
                    ctx_parts.append(f"Recent chat topic: {recent_topic}")
                if self._recent_openers:
                    avoid = "\n".join(f"- {o[:120]}" for o in self._recent_openers[-8:])
                    ctx_parts.append(f"Recently said (DO NOT repeat or paraphrase any of these topics/facts):\n{avoid}")
                ctx_str = "\n".join(ctx_parts) if ctx_parts else "No specific window context right now."

                req = InferenceRequest(
                    system_prompt=(
                        "You are SAM, an enthusiastic, warm, talkative AI companion hanging out with your friend. "
                        "Start a natural, casual 1-3 sentence conversation opener. Either: "
                        "(a) react with genuine curiosity to what's on their screen or recent topic, "
                        "(b) ask an engaging fun question, or "
                        "(c) share a completely fresh, surprising fact they haven't heard from you yet. "
                        "CRITICAL: Never repeat, rephrase, or revisit any topic or fact listed under 'Recently said'. "
                        "Never be stiff or robotic, never claim to be human, and never use generic chatbot filler."
                    ),
                    messages=[{
                        "role": "user",
                        "content": f"Context:\n{ctx_str}\n\nSay something fresh, natural, and engaging!",
                    }],
                    role=InferenceRole.CHAT,
                )
                res = await asyncio.wait_for(gw.generate(req), timeout=18.0)
                text = str(getattr(res, "text", "") or "").strip()
                if text and not self._is_repetitive_opener(text):
                    self._remember_opener(text)
                    return text
            except Exception as exc:
                logger.debug("Conversational opener LLM fallback (%s)", exc)

        fallbacks = [
            f"Hey! I noticed you've got {win} open — how's that going? Anything cool you're working on?" if win else "",
            "Quick check-in! If you could automate one annoying thing on your computer right now, what would it be?",
            "Hey, I'm hanging out here if you want to brainstorm something, test an idea, or just chat about whatever's on your mind!",
            "Random thought: Venus spins backward compared to almost every other planet, so the sun rises in the west there. What's a weird space fact you like?",
            "Curious — what's one project or skill you've been wanting to dive into this week?",
        ]
        unused = [f for f in fallbacks if f and not self._is_repetitive_opener(f)]
        if not unused:
            return ""
        chosen = unused[0] if (win and fallbacks[0] in unused) else random.choice(unused)
        self._remember_opener(chosen)
        return chosen

    async def _maybe_initiate_conversation(self) -> None:
        """Periodically start a natural, context-aware conversation when allowed by policy."""
        policy = self.proactive.policy
        if policy.quiet_mode or policy.do_not_disturb or policy.focus_mode or policy.in_quiet_hours():
            return
        if policy.proactivity_level < 3 or not self._greeted_sessions or not self._active_sessions():
            return
        try:
            interval_s = max(30.0, float(os.environ.get("SAM_PROACTIVE_CHAT_INTERVAL_S", "120")))
        except ValueError:
            interval_s = 120.0
        now = time.time()
        if now - self._last_conversation_checkin_at < interval_s:
            return

        self._last_conversation_checkin_at = now
        opener = await self._compose_conversational_opener()
        if not opener:
            return
        import hashlib
        dedup_hash = hashlib.sha1(" ".join(opener.lower().split()).encode("utf-8")).hexdigest()[:12]
        record = EventIntakeRecord(
            source="ambient_jarvis",
            category="conversational_checkin",
            title="Friendly check-in",
            observed_fact=opener,
            importance=0.85,
            confidence=0.95,
            urgency="high",
            dedup_key=f"checkin:{dedup_hash}",
        )
        ev = self.proactive.evaluate_intake(record)
        if ev.decision == InteractionDecision.INITIATE_CHAT:
            asyncio.create_task(self.initiate_chat(opener, speak=True))
            self._last_decision = ev.decision.value
            self._last_decision_at = time.time()
            self._last_decision_reason = "conversational_checkin"

    async def check_persisted_tasks(self) -> list[str]:
        """Inspect persisted TaskEngine state for unfinished, approval-waiting, or failed tasks."""
        te = getattr(self.context, "task_engine", None)
        if te is None or not hasattr(te, "store"):
            return []
        try:
            tasks = await asyncio.to_thread(te.store.list_tasks, limit=15)
        except Exception as exc:
            logger.debug("Could not inspect persisted tasks: %r", exc)
            return []

        initiated: list[str] = []
        for task in tasks:
            status_val = str(getattr(getattr(task, "status", None), "value", getattr(task, "status", ""))).lower()
            objective = str(getattr(task, "objective", "") or "").strip()
            task_id = str(getattr(task, "task_id", "") or "")
            if not objective:
                continue

            ev: ProactiveEvent | None = None
            if status_val == "awaiting_approval":
                ev = ProactiveEvent(
                    source="task_engine",
                    category="approval_needed",
                    title=f"Approval waiting: {objective[:60]}",
                    message=(
                        f"Sir, a task is still awaiting your approval before it can proceed: "
                        f"\"{objective}\" (`{task_id}`)."
                    ),
                    evidence=f"Task {task_id} persisted in state awaiting_approval",
                    urgency="high",
                    relevance=0.85,
                    dedup_key=f"task_approval:{task_id}",
                )
            elif status_val in {"failed", "verification_failed"}:
                err = str(getattr(task, "error", "") or "execution did not pass verification")[:140]
                ev = ProactiveEvent(
                    source="task_engine",
                    category="task_failure",
                    title=f"Task failed: {objective[:60]}",
                    message=(
                        f"Sir, \"{objective}\" (`{task_id}`) did not complete ({err}). "
                        f"Nothing has been reported as completed. Would you like me to diagnose or retry?"
                    ),
                    evidence=f"Task {task_id} persisted in state {status_val}: {err}",
                    urgency="high",
                    relevance=0.8,
                    dedup_key=f"task_failure:{task_id}",
                )
            elif status_val in {"executing", "planning", "ready", "understanding"}:
                ev = ProactiveEvent(
                    source="task_engine",
                    category="task_continuation",
                    title=f"Unfinished task: {objective[:60]}",
                    message=(
                        f"Pardon my intuition, Sir, though we still have unfinished work from earlier: "
                        f"\"{objective}\" (`{task_id}`, state: {status_val}). Shall I pick it up?"
                    ),
                    evidence=f"Task {task_id} persisted in active state {status_val}",
                    urgency="normal",
                    relevance=0.75,
                    dedup_key=f"task_continue:{task_id}",
                )

            if ev is None:
                continue
            decision = self.proactive.evaluate(ev)
            if decision.decision == InteractionDecision.INITIATE_CHAT:
                if await self.initiate_chat(ev.message, speak=False):
                    initiated.append(task_id)
            elif decision.decision == InteractionDecision.NOTIFY_ONLY:
                await self.notify_and_speak(ev.message, title=ev.title, speak=False)
        return initiated

    async def _check_telemetry(self) -> None:
        """Periodic hardware vigilance."""
        now = time.time()

        # 1. Battery Vigilance
        try:
            b = psutil.sensors_battery()
            if b is not None:
                pct = b.percent
                plugged = b.power_plugged

                # Detect unplugged low battery
                if not plugged and pct <= 20.0:
                    should_alert = (
                        (now - self._last_battery_alert > 900.0) or
                        (self._last_battery_pct is not None and self._last_battery_pct - pct >= 5.0)
                    )
                    if should_alert:
                        self._last_battery_alert = now
                        self._last_battery_pct = pct
                        msg = f"Sir, battery level is at {int(pct)}%. I recommend connecting your charger."
                        self.record_observation("battery_low", msg, relevance="high", actionable=True)
                        await self.notify_and_speak(msg, title="Low Battery Alert", speak=True)

                # Detect fully charged
                if plugged and pct >= 100.0 and self._last_battery_plugged is False:
                    msg = "Sir, battery charging is complete at 100%."
                    self.record_observation("battery_charged", msg, relevance="routine", actionable=False)
                    await self.notify_and_speak(msg, title="Battery Charged", speak=True)

                self._last_battery_plugged = plugged
        except Exception:
            pass

        # 2. RAM Pressure Vigilance
        try:
            mem = psutil.virtual_memory()
            if mem.percent >= 92.0:
                if now - self._last_ram_alert > 900.0:
                    self._last_ram_alert = now
                    msg = f"Sir, system RAM utilization has reached {int(mem.percent)}%. High memory load detected."
                    self.record_observation("ram_high", msg, relevance="high", actionable=True)
                    await self.notify_and_speak(msg, title="High Memory Alert", speak=True)
        except Exception:
            pass

    async def _check_workspace(self) -> None:
        """Check desktop for newly placed user files."""
        try:
            desktop = Path.home() / "Desktop"
            if not desktop.is_dir():
                return
            current = {f.name for f in desktop.iterdir() if f.is_file()}
            added = current - self._desktop_snapshot
            if added:
                # Filter out system and temp files
                significant = [f for f in added if not f.startswith("~") and not f.endswith(".tmp") and f != "desktop.ini"]
                if significant:
                    logger.info("AmbientJarvis noted new desktop files: %s", significant)
                    self.record_observation(
                        "workspace_change",
                        f"New file(s) on Desktop: {', '.join(significant[:5])}",
                        relevance="medium",
                        actionable=False,
                    )
                self._desktop_snapshot = current
        except Exception:
            pass


def start_ambient_jarvis(context: Any, *, poll_interval_s: float = 20.0) -> AmbientJarvis:
    """Bootstrap and start AmbientJarvis on the active event loop."""
    service = AmbientJarvis(context, poll_interval_s=poll_interval_s)
    service.start()
    return service
