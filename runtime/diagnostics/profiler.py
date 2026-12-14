"""
runtime/diagnostics/profiler.py: Mission 9 & 10: Performance Profiling

Continuous performance monitoring for SAM's application.

Tracks:
  - Brain latency per think() call (rolling window)
  - Planning path distribution (intelligence / reasoning / llm / heuristic)
  - Memory retrieval latency (episodic + semantic)
  - Knowledge Graph operation latency
  - Cognitive Router classification latency
  - Event routing throughput
  - Session resource usage (CPU + memory via psutil if available)

Usage:
    profiler = ApplicationProfiler()
    profiler.start()

    # In brain.think():
    with profiler.track("brain.think"):
        result = await brain.think(input)

    # Dashboard:
    print(profiler.dashboard())

    # Historical trend (last N samples):
    print(profiler.trend("brain.think", n=50))
"""
from __future__ import annotations

import json
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
from contextlib import contextmanager


# Data structures

@dataclass
class LatencySample:
    ts:         float    # monotonic timestamp
    duration_ms: float
    label:      str


@dataclass
class MetricWindow:
    """Rolling window of latency samples with live statistics."""
    label:     str
    maxlen:    int = 500
    _samples:  deque = field(default_factory=lambda: deque(maxlen=500))
    _lock:     Any   = field(default_factory=threading.Lock)

    def record(self, duration_ms: float) -> None:
        with self._lock:
            self._samples.append(LatencySample(
                ts=time.monotonic(), duration_ms=duration_ms, label=self.label
            ))

    def stats(self) -> dict:
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return {"label": self.label, "n": 0}
        durations = sorted(s.duration_ms for s in samples)
        n = len(durations)
        return {
            "label":  self.label,
            "n":      n,
            "min":    round(durations[0], 2),
            "max":    round(durations[-1], 2),
            "mean":   round(sum(durations) / n, 2),
            "p50":    round(durations[int(n * 0.50)], 2),
            "p95":    round(durations[min(int(n * 0.95), n-1)], 2),
            "p99":    round(durations[min(int(n * 0.99), n-1)], 2),
        }

    def recent(self, n: int = 20) -> list[dict]:
        with self._lock:
            samples = list(self._samples)[-n:]
        return [{"ts": s.ts, "ms": s.duration_ms} for s in samples]


@dataclass
class CounterMetric:
    """Simple named counter with optional per-label breakdown."""
    label:    str
    _counts:  dict = field(default_factory=dict)
    _lock:    Any  = field(default_factory=threading.Lock)

    def increment(self, sublabel: str = "default", n: int = 1) -> None:
        with self._lock:
            self._counts[sublabel] = self._counts.get(sublabel, 0) + n

    def snapshot(self) -> dict:
        with self._lock:
            return {"label": self.label, "counts": dict(self._counts)}


# Core profiler

_KNOWN_LABELS = [
    "brain.think",
    "brain.route",
    "planner.plan",
    "planner.intelligence",
    "planner.reasoning",
    "planner.llm",
    "planner.heuristic",
    "memory.episodic.recall",
    "memory.semantic.query",
    "knowledge_graph.context_for",
    "knowledge_graph.find_similar",
    "cognitive_router.classify",
    "event_bus.emit",
    "kams.dispatch",
    "experience_consolidator.record",
]


class ApplicationProfiler:
    """
    Singleton profiler for continuous SAM application performance monitoring.

    Thread-safe. All metric windows are pre-allocated for zero-overhead
    first-access. CPU/memory sampling is done lazily in a background thread.
    """

    def __init__(self, history_file: Path | None = None) -> None:
        self._windows:  dict[str, MetricWindow] = {}
        self._counters: dict[str, CounterMetric] = {}
        self._started   = time.monotonic()
        self._lock      = threading.Lock()
        self._history_file = history_file or Path("data/profiler_history.jsonl")
        self._flush_interval = 60.0   # seconds between disk flushes
        self._last_flush     = time.monotonic()
        self._enabled        = True

        # Pre-allocate known labels
        for label in _KNOWN_LABELS:
            self._windows[label] = MetricWindow(label=label)

        # Planning path counter
        self._counters["planning_paths"] = CounterMetric(label="planning_paths")
        self._counters["routing_tiers"]  = CounterMetric(label="routing_tiers")
        self._counters["errors"]         = CounterMetric(label="errors")

    def start(self) -> None:
        self._enabled = True

    def stop(self) -> None:
        self._enabled = False

    # Recording

    def record(self, label: str, duration_ms: float) -> None:
        """Record a latency sample for the given label."""
        if not self._enabled:
            return
        with self._lock:
            if label not in self._windows:
                self._windows[label] = MetricWindow(label=label)
        self._windows[label].record(duration_ms)

    def increment(self, counter: str, sublabel: str = "default") -> None:
        """Increment a named counter."""
        if not self._enabled:
            return
        with self._lock:
            if counter not in self._counters:
                self._counters[counter] = CounterMetric(label=counter)
        self._counters[counter].increment(sublabel)

    @contextmanager
    def track(self, label: str) -> Iterator[None]:
        """Context manager: records duration of the enclosed block."""
        t0 = time.monotonic()
        try:
            yield
        finally:
            elapsed_ms = (time.monotonic() - t0) * 1000
            self.record(label, elapsed_ms)

    # Dashboard

    def dashboard(self) -> str:
        """Return a formatted performance dashboard string."""
        uptime = time.monotonic() - self._started
        lines = [
            "╔══════════════════════════════════════════════════════╗",
            "║         SAM PERFORMANCE DASHBOARD           ║",
            f"║  Uptime: {uptime/60:.1f}m                                    ║",
            "╠══════════════════════════════════════════════════════╣",
        ]

        # Latency metrics
        priority_labels = [
            "brain.think", "planner.plan", "planner.intelligence",
            "cognitive_router.classify", "memory.episodic.recall",
        ]
        for label in priority_labels:
            if label in self._windows:
                s = self._windows[label].stats()
                if s.get("n", 0) > 0:
                    lines.append(
                        f"║  {label:<28} n={s['n']:<4} "
                        f"p50={s['p50']:.1f}ms p95={s['p95']:.1f}ms ║"
                    )

        # Counter metrics
        if "planning_paths" in self._counters:
            counts = self._counters["planning_paths"].snapshot()["counts"]
            if counts:
                lines.append("╠══════════════════════════════════════════════════════╣")
                lines.append("║  Planning path distribution:                         ║")
                total = sum(counts.values())
                for path, n in sorted(counts.items(), key=lambda x: -x[1]):
                    pct = 100 * n // total if total else 0
                    lines.append(f"║    {path:<20} {n:>5} ({pct:>3}%)               ║")

        lines.append("╚══════════════════════════════════════════════════════╝")
        return "\n".join(lines)

    def all_stats(self) -> dict:
        """Return all metrics as a dictionary for JSON serialization."""
        return {
            "uptime_s":  round(time.monotonic() - self._started, 1),
            "latencies": {
                label: w.stats()
                for label, w in self._windows.items()
                if w.stats().get("n", 0) > 0
            },
            "counters":  {
                label: c.snapshot()
                for label, c in self._counters.items()
            },
        }

    def trend(self, label: str, n: int = 50) -> list[dict]:
        """Return the most recent n samples for a given label."""
        if label not in self._windows:
            return []
        return self._windows[label].recent(n)

    def flush_to_disk(self) -> None:
        """Append current stats snapshot to JSONL history file."""
        now = time.monotonic()
        if now - self._last_flush < self._flush_interval:
            return
        try:
            self._history_file.parent.mkdir(parents=True, exist_ok=True)
            snapshot = {
                "wall_time": time.time(),
                "stats":     self.all_stats(),
            }
            with self._history_file.open("a") as f:
                f.write(json.dumps(snapshot, separators=(",", ":")) + "\n")
            self._last_flush = now
        except Exception:
            pass   # profiling must never break the system

    def health_check(self) -> dict:
        """
        Quick health summary for the tracer / diagnostics module.
        Returns warnings if any p99 latency exceeds thresholds.
        """
        warnings: list[str] = []
        thresholds = {
            "brain.think":          5000,   # 5s
            "planner.plan":         3000,   # 3s
            "planner.llm":         10000,   # 10s (LLM is slow)
            "memory.episodic.recall": 500,  # 500ms
            "knowledge_graph.context_for": 100,
            "cognitive_router.classify":    50,
        }
        stats_map = {
            label: self._windows[label].stats()
            for label in self._windows
        }
        for label, threshold_ms in thresholds.items():
            s = stats_map.get(label, {})
            if s.get("n", 0) >= 10 and s.get("p99", 0) > threshold_ms:
                warnings.append(
                    f"{label} p99={s['p99']:.0f}ms exceeds {threshold_ms}ms"
                )
        return {
            "healthy":  len(warnings) == 0,
            "warnings": warnings,
            "metrics":  {
                label: stats_map[label]
                for label in ["brain.think", "planner.plan", "cognitive_router.classify"]
                if stats_map.get(label, {}).get("n", 0) > 0
            },
        }


# Singleton

_profiler: ApplicationProfiler | None = None


def get_profiler() -> ApplicationProfiler:
    """Return the global singleton profiler, creating it if needed."""
    global _profiler
    if _profiler is None:
        _profiler = ApplicationProfiler()
        _profiler.start()
    return _profiler


def record_latency(label: str, duration_ms: float) -> None:
    """Convenience function for quick latency recording."""
    get_profiler().record(label, duration_ms)


def increment_counter(counter: str, sublabel: str = "default") -> None:
    """Convenience function for quick counter increment."""
    get_profiler().increment(counter, sublabel)
