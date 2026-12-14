"""
integration_layer/performance_monitor.py

Phase 7 + Phase 9: Performance & Observability upgrade.

A lightweight background monitor that:
  1. Tracks rolling latency histograms per operation (think, route, retrieve)
  2. Samples memory RSS periodically
  3. Counts event throughput
  4. Detects performance regressions (latency spikes, memory leaks)
  5. Exposes a metrics dict compatible with the HealthReport

Runs as an asyncio task alongside the main runtime: never blocks.
Designed to add <0.1ms overhead per operation via deque counters.

Usage in bootstrap:
    monitor = PerformanceMonitor()
    monitor.start_background_task(loop)
    context.performance_monitor = monitor

Usage in chat runtime:
    with monitor.time("brain.think"):
        response = await brain.think(...)

Usage in diagnostics:
    metrics = monitor.snapshot()
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generator, Optional

_log = logging.getLogger("sam.performance_monitor")


# Latency histogram (rolling window)

class RollingLatency:
    """Maintains a rolling window of the last N durations in milliseconds."""

    def __init__(self, window: int = 100) -> None:
        self._data: deque[float] = deque(maxlen=window)

    def record(self, ms: float) -> None:
        self._data.append(ms)

    @property
    def count(self) -> int:
        return len(self._data)

    @property
    def mean(self) -> float:
        return sum(self._data) / len(self._data) if self._data else 0.0

    @property
    def p50(self) -> float:
        return self._percentile(50)

    @property
    def p95(self) -> float:
        return self._percentile(95)

    @property
    def p99(self) -> float:
        return self._percentile(99)

    def _percentile(self, p: int) -> float:
        if not self._data:
            return 0.0
        sorted_data = sorted(self._data)
        idx = int(len(sorted_data) * p / 100)
        return sorted_data[min(idx, len(sorted_data) - 1)]

    def as_dict(self) -> dict:
        return {
            "count": self.count,
            "mean_ms": round(self.mean, 2),
            "p50_ms":  round(self.p50, 2),
            "p95_ms":  round(self.p95, 2),
            "p99_ms":  round(self.p99, 2),
        }


# Memory RSS sampler

def _rss_mb() -> float:
    """Current process RSS in megabytes. Returns 0.0 if unavailable."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1024 / 1024
    except Exception:
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except Exception:
            return 0.0


# PerformanceMonitor

@dataclass
class OperationAlert:
    operation: str
    kind:      str     # "latency_spike" | "memory_growth"
    value:     float
    threshold: float
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {
            "operation": self.operation,
            "kind":      self.kind,
            "value":     round(self.value, 2),
            "threshold": round(self.threshold, 2),
            "ts":        self.timestamp,
        }


class PerformanceMonitor:
    """
    Background performance monitor for SAM's runtime.

    Thread-safe for asyncio usage. One instance per runtime context.
    """

    # Alert thresholds
    LATENCY_SPIKE_MS   = 2000.0   # warn if think() > 2s
    MEMORY_GROWTH_MB   = 200.0    # warn if RSS grows > 200MB in one interval
    SAMPLE_INTERVAL_S  = 30.0     # memory sampling interval

    def __init__(self) -> None:
        self._latencies:  dict[str, RollingLatency] = {}
        self._counters:   dict[str, int]             = {}
        self._alerts:     deque[OperationAlert]      = deque(maxlen=50)
        self._rss_history: deque[tuple[float, float]] = deque(maxlen=60)  # (ts, mb)
        self._start_time  = time.time()
        self._bg_task: Optional[asyncio.Task] = None

    # Timing context manager

    @contextmanager
    def time(self, operation: str) -> Generator[None, None, None]:
        """Usage: with monitor.time('brain.think'): ..."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            ms = (time.perf_counter() - t0) * 1000
            self.record_latency(operation, ms)

    def record_latency(self, operation: str, ms: float) -> None:
        if operation not in self._latencies:
            self._latencies[operation] = RollingLatency()
        self._latencies[operation].record(ms)
        self._counters[operation] = self._counters.get(operation, 0) + 1

        # Alert on latency spike
        if ms > self.LATENCY_SPIKE_MS and operation == "brain.think":
            self._alerts.append(OperationAlert(
                operation=operation, kind="latency_spike",
                value=ms, threshold=self.LATENCY_SPIKE_MS,
            ))
            _log.warning("[PERF] Latency spike: %s = %.0fms", operation, ms)

    def increment(self, counter: str, n: int = 1) -> None:
        self._counters[counter] = self._counters.get(counter, 0) + n

    # Background task

    def start_background_task(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        """Start the background memory sampler. Call once after boot."""
        try:
            self._bg_task = asyncio.ensure_future(self._background_loop())
        except RuntimeError:
            pass  # no running event loop: skip background task

    async def _background_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self.SAMPLE_INTERVAL_S)
                rss = _rss_mb()
                ts  = time.time()
                self._rss_history.append((ts, rss))

                # Alert on rapid memory growth
                if len(self._rss_history) >= 2:
                    prev_ts, prev_rss = self._rss_history[-2]
                    growth = rss - prev_rss
                    if growth > self.MEMORY_GROWTH_MB:
                        self._alerts.append(OperationAlert(
                            operation="process", kind="memory_growth",
                            value=rss, threshold=prev_rss + self.MEMORY_GROWTH_MB,
                        ))
                        _log.warning("[PERF] Memory growth: %.0f MB (was %.0f)", rss, prev_rss)

                _log.debug("[PERF] RSS=%.1fMB operations=%d", rss, sum(self._counters.values()))
            except asyncio.CancelledError:
                break
            except Exception as e:
                _log.debug("Performance monitor error: %s", e)

    def stop(self) -> None:
        if self._bg_task:
            self._bg_task.cancel()

    # Snapshot / reporting

    def snapshot(self) -> dict:
        """Full performance metrics dict: used by health reports."""
        rss_now = self._rss_history[-1][1] if self._rss_history else _rss_mb()
        return {
            "uptime_s":    round(time.time() - self._start_time, 1),
            "rss_mb":      round(rss_now, 1),
            "counters":    dict(self._counters),
            "latencies":   {k: v.as_dict() for k, v in self._latencies.items()},
            "alert_count": len(self._alerts),
            "recent_alerts": [a.as_dict() for a in list(self._alerts)[-5:]],
        }

    def latency_for(self, operation: str) -> dict:
        lat = self._latencies.get(operation)
        return lat.as_dict() if lat else {}

    def is_healthy(self) -> bool:
        """True if no recent high-severity alerts."""
        if not self._alerts:
            return True
        recent_spikes = [
            a for a in list(self._alerts)[-10:]
            if a.kind == "latency_spike" and time.time() - a.timestamp < 300
        ]
        return len(recent_spikes) < 3


# Module-level singleton
_monitor: Optional[PerformanceMonitor] = None


def get_monitor() -> PerformanceMonitor:
    global _monitor
    if _monitor is None:
        _monitor = PerformanceMonitor()
    return _monitor
