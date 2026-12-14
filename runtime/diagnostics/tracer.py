"""runtime.diagnostics.tracer: structured pipeline tracing for SAM.

Attaches to a RuntimeContext and emits structured log records at each
stage of the cognitive pipeline:

  [INPUT]    raw user text received
  [ROUTING]  Tier 0 routing decision (Tier 1-4, reason)
  [BRAIN]    brain.think() start / complete / error
  [MEMORY]   memory consolidation events
  [RESPONSE] final text assembled for the user
  [STT]      speech-to-text transcript (voice path)
  [TTS]      text-to-speech dispatch (voice path)
  [OUTPUT]   OutputEvent dispatched to UI
  [ERROR]    any exception in the pipeline
  [HEALTH]   periodic health snapshots
  [KG]       knowledge graph read/write events
  [KAMS]     learning intent dispatch events

All records use structured `extra=` dicts so log aggregators (ELK,
Loki, Datadog, etc.) can index them. The tracer adds zero overhead when
sam.tracer logger is set to WARNING or above.

Usage:
    tracer = PipelineTracer()
    tracer.attach(context)          # subscribes to EventRouter

    # Context-manager style (auto-detach):
    with PipelineTracer.activated(context):
        ...
"""
from __future__ import annotations

import logging
import time
from typing import Any

_log = logging.getLogger("sam.tracer")

# Per-stage log helpers

def trace_input(text: str, session_id: str, modality: str = "text") -> None:
    _log.info("[INPUT] session=%s modality=%s len=%d preview=%r",
              session_id, modality, len(text), text[:60])


def trace_routing(decision: str, session_id: str) -> None:
    _log.info("[ROUTING] session=%s %s", session_id, decision)


def trace_brain_start(session_id: str) -> None:
    _log.debug("[BRAIN] start session=%s", session_id)


def trace_brain_complete(response: str | None, session_id: str, duration_s: float) -> None:
    _log.info(
        "[BRAIN] complete session=%s dur=%.3fs response_len=%d",
        session_id, duration_s,
        len(response) if response else 0,
    )


def trace_brain_error(exc: Exception, session_id: str) -> None:
    _log.error("[BRAIN] error session=%s exc=%r", session_id, exc)


def trace_response(text: str, session_id: str, kind: str = "") -> None:
    _log.info("[RESPONSE] session=%s kind=%s preview=%r", session_id, kind, text[:80])


def trace_output(output_kind: str, session_id: str) -> None:
    _log.debug("[OUTPUT] session=%s kind=%s", session_id, output_kind)


def trace_stt(transcript: str, session_id: str, confidence: float = 1.0) -> None:
    _log.info("[STT] session=%s conf=%.2f transcript=%r", session_id, confidence, transcript[:60])


def trace_stt_result(
    transcript: str,
    confidence: float,
    is_final: bool,
    session_id: str = "",
) -> None:
    """Trace the completed STT result after decoding: distinct from
    trace_stt (which logs the raw incoming transcript) so callers can
    distinguish the decode-start event from the final confirmed result."""
    _log.info(
        "[STT_RESULT] session=%s conf=%.2f final=%s transcript=%r",
        session_id, float(confidence or 0), is_final, transcript[:80],
    )


def trace_tts(text: str, session_id: str, engine: str = "unknown") -> None:
    _log.debug("[TTS] session=%s engine=%s text_len=%d", session_id, engine, len(text))


def trace_tts_result(
    audio_bytes: bytes | None,
    engine: object | None,
    success: bool,
    session_id: str = "",
) -> None:
    """Trace the completed TTS synthesis result: distinct from trace_tts
    (which logs the text before synthesis) so callers can observe the
    actual audio payload and success/failure of the synthesis step."""
    byte_count = len(audio_bytes) if audio_bytes is not None else 0
    _log.debug(
        "[TTS_RESULT] session=%s success=%s bytes=%d",
        session_id, success, byte_count,
    )


def trace_voice_event(
    event: str,
    session_id: str = "",
    **extra: object,
) -> None:
    """Generic voice-pipeline lifecycle event trace (e.g. 'audio received
    for transcription', 'barge-in detected', 'wake word fired').  Extra
    keyword arguments are appended as key=value pairs so structured log
    consumers can parse them without regex."""
    extras = " ".join(f"{k}={v}" for k, v in extra.items())
    _log.debug("[VOICE] %s session=%s %s", event, session_id, extras)


def trace_memory_event(event_type: str, detail: str, session_id: str = "") -> None:
    _log.debug("[MEMORY] type=%s detail=%s session=%s", event_type, detail, session_id)


def trace_kg_event(event_type: str, label: str = "", detail: str = "") -> None:
    _log.debug("[KG] type=%s label=%r detail=%s", event_type, label, detail)


def trace_kams_event(intent: str, topic: str, session_id: str = "") -> None:
    _log.info("[KAMS] intent=%s topic=%r session=%s", intent, topic, session_id)


def trace_error(stage: str, exc: Exception, session_id: str = "") -> None:
    _log.error("[ERROR] stage=%s session=%s exc=%r", stage, session_id, exc, exc_info=True)


# Timeline snapshot

class Timeline:
    """Lightweight ordered list of (timestamp, stage, detail) entries.
    One Timeline per conversation turn: lets a developer replay what
    SAM did and when, down to the millisecond.
    """

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self._entries: list[dict] = []

    def mark(self, stage: str, detail: str = "") -> None:
        elapsed_ms = (time.perf_counter() - self._t0) * 1000
        self._entries.append({
            "elapsed_ms": round(elapsed_ms, 2),
            "stage": stage,
            "detail": detail,
        })

    def as_list(self) -> list[dict]:
        return list(self._entries)

    def render(self) -> str:
        lines = ["Timeline:"]
        for e in self._entries:
            lines.append(f"  +{e['elapsed_ms']:>8.1f}ms  [{e['stage']}]  {e['detail']}")
        return "\n".join(lines)


# PipelineTracer

class PipelineTracer:
    """Subscribes to the EventRouter and logs every pipeline event in
    structured form. Attaches / detaches cleanly so multiple tracers can
    coexist (useful in tests that want isolated event capture).
    """

    def __init__(self, name: str = "default") -> None:
        self._name = name
        self._context: Any = None
        self._attached = False
        self._event_count = 0
        self._start_time = time.time()

    def attach(self, context) -> None:
        """Subscribe to context.router. Idempotent."""
        if self._attached:
            return
        self._context = context
        if context.router is not None:
            context.router.subscribe_all(self._on_event)
            self._attached = True
            _log.debug("PipelineTracer '%s' attached", self._name)

    def detach(self) -> None:
        if not self._attached or self._context is None:
            return
        if self._context.router is not None:
            self._context.router.unsubscribe_all(self._on_event)
        self._attached = False
        _log.debug("PipelineTracer '%s' detached after %d events",
                   self._name, self._event_count)

    def _on_event(self, event) -> None:
        self._event_count += 1
        kind = str(getattr(event, "kind", "unknown"))
        payload = getattr(event, "payload", {}) or {}
        session_id = payload.get("session_id", "")
        msg = payload.get("message", {}) or {}

        if "MESSAGE_CREATED" in kind:
            content = msg.get("content", "")
            _log.info("[EVENT] MESSAGE_CREATED session=%s preview=%r",
                      session_id or msg.get("sessionId", ""), content[:50])

        elif "THOUGHT_STARTED" in kind:
            _log.debug("[EVENT] THOUGHT_STARTED session=%s",
                       session_id or msg.get("sessionId", ""))

        elif "THOUGHT_COMPLETE" in kind:
            content = msg.get("content", "")
            _log.info("[EVENT] THOUGHT_COMPLETE session=%s response_len=%d",
                      session_id or msg.get("sessionId", ""), len(content))

        elif "THOUGHT_PROGRESS" in kind:
            text = payload.get("text", "")
            _log.debug("[EVENT] THOUGHT_PROGRESS len=%d", len(str(text)))

        elif "MEMORY_EVENT" in kind:
            _log.debug("[EVENT] MEMORY_EVENT payload=%s", str(payload)[:80])

        elif "COMPONENT_HEALTH" in kind:
            component = payload.get("component_id", "?")
            status = payload.get("status", "?")
            _log.debug("[EVENT] COMPONENT_HEALTH component=%s status=%s", component, status)

        elif "NOTICE" in kind:
            _log.debug("[EVENT] NOTICE payload=%s", str(payload)[:80])

    # Context manager

    @classmethod
    def activated(cls, context, name: str = "ctx"):
        """Return a context manager that attaches/detaches automatically."""
        return _TracerContext(cls(name=name), context)

    def stats(self) -> dict:
        return {
            "name": self._name,
            "attached": self._attached,
            "event_count": self._event_count,
            "uptime_s": round(time.time() - self._start_time, 2),
        }


class _TracerContext:
    def __init__(self, tracer: PipelineTracer, context) -> None:
        self._tracer = tracer
        self._ctx = context

    def __enter__(self) -> PipelineTracer:
        self._tracer.attach(self._ctx)
        return self._tracer

    def __exit__(self, *_) -> None:
        self._tracer.detach()


# Phase 9: Performance-aware tracing

class PerformanceAwareTracer(PipelineTracer):
    """
    Extends PipelineTracer with per-operation latency tracking and
    automatic alert logging when operations exceed thresholds.

    This is the preferred tracer for production use: it gives
    developers real-time visibility into application performance.
    """

    _THRESHOLDS_MS = {
        "brain.think":     2000.0,
        "kg.query":         500.0,
        "memory.retrieve":  300.0,
        "stt.transcribe":  3000.0,
    }

    def __init__(self, name: str = "perf") -> None:
        super().__init__(name=name)
        self._op_start:  dict[str, float] = {}
        self._op_totals: dict[str, list[float]] = {}

    def begin_op(self, op: str) -> None:
        """Mark start of a named operation."""
        self._op_start[op] = time.perf_counter()

    def end_op(self, op: str, session_id: str = "") -> float:
        """Mark end; returns duration_ms. Logs alert if threshold exceeded."""
        t0 = self._op_start.pop(op, None)
        if t0 is None:
            return 0.0
        ms = (time.perf_counter() - t0) * 1000
        self._op_totals.setdefault(op, []).append(ms)
        threshold = self._THRESHOLDS_MS.get(op)
        if threshold and ms > threshold:
            _log.warning(
                "[PERF ALERT] %s exceeded threshold: %.0fms > %.0fms session=%s",
                op, ms, threshold, session_id,
            )
        else:
            _log.debug("[PERF] %s = %.1fms session=%s", op, ms, session_id)
        return ms

    def latency_report(self) -> dict:
        """Return a performance summary for all tracked operations."""
        report = {}
        for op, times in self._op_totals.items():
            if not times:
                continue
            report[op] = {
                "count":   len(times),
                "mean_ms": round(sum(times) / len(times), 2),
                "max_ms":  round(max(times), 2),
                "min_ms":  round(min(times), 2),
            }
        return report

    def _on_event(self, event) -> None:
        super()._on_event(event)
        kind = str(getattr(event, "kind", ""))
        session_id = getattr(event, "session_id", "")
        if "THOUGHT_STARTED" in kind:
            self.begin_op("brain.think")
        elif "THOUGHT_COMPLETE" in kind or "THOUGHT_FAILED" in kind:
            self.end_op("brain.think", session_id)
