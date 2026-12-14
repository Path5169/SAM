from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from threading import RLock

from ..models.perception_signal import PerceptionSignal
from ..models.perception_event import PerceptionEvent

_HISTORY_LIMIT = 500


@dataclass
class DiagnosticsSnapshot:
    """Point-in-time view of Perception activity, for external inspection."""

    signals_received: int
    events_generated: int
    noise_suppressed: int
    change_suppressed: int
    reflexes_triggered: int
    per_module_signal_counts: dict[str, int]
    average_pipeline_latency_ms: float
    recent_events: list[PerceptionEvent]


class SensoryDiagnostics:
    """
    Tracks Perception activity for debugging and health monitoring.

    Records counters and a bounded rolling history. Does not interpret
    perception: purely observational accounting of the pipeline.
    Thread-safe.
    """

    def __init__(self, history_limit: int = _HISTORY_LIMIT) -> None:
        self._lock = RLock()
        self._signals_received = 0
        self._events_generated = 0
        self._noise_suppressed = 0
        self._change_suppressed = 0
        self._reflexes_triggered = 0
        self._per_module_counts: dict[str, int] = defaultdict(int)
        self._latencies_ms: deque[float] = deque(maxlen=history_limit)
        self._recent_events: deque[PerceptionEvent] = deque(maxlen=history_limit)

    def record_signal_received(self, signal: PerceptionSignal) -> None:
        with self._lock:
            self._signals_received += 1
            self._per_module_counts[signal.source_module] += 1

    def record_noise_suppressed(self, signal: PerceptionSignal) -> None:
        with self._lock:
            self._noise_suppressed += 1

    def record_change_suppressed(self, signal: PerceptionSignal) -> None:
        with self._lock:
            self._change_suppressed += 1

    def record_event_generated(self, event: PerceptionEvent) -> None:
        with self._lock:
            self._events_generated += 1
            self._recent_events.append(event)
            latency = event.metadata.get("capture_latency_ms")
            if latency is not None:
                self._latencies_ms.append(latency)

    def record_reflex_triggered(self, event: PerceptionEvent) -> None:
        with self._lock:
            self._reflexes_triggered += 1

    def snapshot(self) -> DiagnosticsSnapshot:
        with self._lock:
            avg_latency = (
                sum(self._latencies_ms) / len(self._latencies_ms)
                if self._latencies_ms else 0.0
            )
            return DiagnosticsSnapshot(
                signals_received=self._signals_received,
                events_generated=self._events_generated,
                noise_suppressed=self._noise_suppressed,
                change_suppressed=self._change_suppressed,
                reflexes_triggered=self._reflexes_triggered,
                per_module_signal_counts=dict(self._per_module_counts),
                average_pipeline_latency_ms=round(avg_latency, 3),
                recent_events=list(self._recent_events)[-20:],
            )

    def suppression_rate(self) -> float:
        """Fraction of received signals that did not become PerceptionEvents."""
        with self._lock:
            if self._signals_received == 0:
                return 0.0
            suppressed = self._noise_suppressed + self._change_suppressed
            return round(suppressed / self._signals_received, 4)
