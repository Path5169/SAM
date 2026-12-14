"""runtime/diagnostics/harness_metrics.py

Structured Observability & Correlation Tracing for the SAM Harness.
Collects deterministic counters, latency/duration metrics, and
correlation-ID traces with automatic secret redaction.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from security.redaction import redact_structure


@dataclass
class TraceSpan:
    correlation_id: str
    stage: str
    component: str
    status: str
    duration_ms: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class HarnessObservability:
    """Thread-safe metrics and trace collector for SAM harness operations."""

    def __init__(self, max_traces: int = 1000) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, int] = defaultdict(int)
        self._durations_ms: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=200))
        self._traces: dict[str, list[TraceSpan]] = defaultdict(list)
        self._trace_order: deque[str] = deque(maxlen=max_traces)

    def inc(self, metric: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[metric] += amount

    def observe_duration(self, metric: str, duration_ms: float) -> None:
        with self._lock:
            self._durations_ms[metric].append(float(duration_ms))

    def record_span(
        self,
        correlation_id: str,
        stage: str,
        component: str,
        status: str,
        *,
        duration_ms: float = 0.0,
        detail: dict[str, Any] | None = None,
    ) -> None:
        safe_detail = redact_structure(detail or {})
        span = TraceSpan(
            correlation_id=correlation_id,
            stage=stage,
            component=component,
            status=status,
            duration_ms=duration_ms,
            detail=safe_detail,
        )
        with self._lock:
            if correlation_id not in self._traces:
                if len(self._trace_order) == self._trace_order.maxlen:
                    evicted = self._trace_order[0]
                    self._traces.pop(evicted, None)
                self._trace_order.append(correlation_id)
            self._traces[correlation_id].append(span)

    def get_trace(self, correlation_id: str) -> list[dict[str, Any]]:
        with self._lock:
            spans = self._traces.get(correlation_id, [])
            return [
                {
                    "correlation_id": s.correlation_id,
                    "stage": s.stage,
                    "component": s.component,
                    "status": s.status,
                    "duration_ms": s.duration_ms,
                    "detail": s.detail,
                    "timestamp": s.timestamp,
                }
                for s in spans
            ]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            latencies = {}
            for k, vals in self._durations_ms.items():
                if vals:
                    sorted_v = sorted(vals)
                    latencies[k] = {
                        "count": len(sorted_v),
                        "avg_ms": round(sum(sorted_v) / len(sorted_v), 2),
                        "p95_ms": round(sorted_v[min(len(sorted_v) - 1, int(len(sorted_v) * 0.95))], 2),
                        "max_ms": round(sorted_v[-1], 2),
                    }
            total_tasks = self._counters.get("tasks_completed", 0) + self._counters.get("tasks_failed", 0)
            total_tools = self._counters.get("tool_calls_total", 0)
            return {
                "counters": dict(self._counters),
                "latencies": latencies,
                "rates": {
                    "task_completion_rate": round(
                        self._counters.get("tasks_completed", 0) / total_tasks, 4
                    ) if total_tasks else 1.0,
                    "tool_success_rate": round(
                        (total_tools - self._counters.get("tool_calls_failed", 0)) / total_tools, 4
                    ) if total_tools else 1.0,
                },
                "active_trace_count": len(self._traces),
            }
