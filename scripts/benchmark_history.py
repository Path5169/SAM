"""
Shared historical tracking for SAM's benchmark scripts.

Every benchmark run (routing benchmark, real-task benchmark, and any future
ones) appends one JSON line here instead of each script inventing its own
format. This is what lets "compare before vs after" (mission spec, Regression
Validation section) be an actual diff over time instead of a one-off number
that gets overwritten on the next run.

Format: data/reports/benchmark_history.jsonl, one JSON object per line:
    {"timestamp": 1751328000.0, "benchmark": "engineering_benchmark",
     "metrics": {...}, "git_note": "optional free-text, e.g. commit/change summary"}

Deliberately dependency-free (stdlib only) so every benchmark script can
import it without adding a new requirement.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

HISTORY_PATH = Path(__file__).resolve().parent.parent / "reports" / "benchmark_history.jsonl"


def record(benchmark: str, metrics: dict, note: str = "") -> None:
    """Append one benchmark run to the shared history log. Never raises --
    a broken history file must never fail a benchmark run itself."""
    try:
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": time.time(),
            "benchmark": benchmark,
            "metrics": metrics,
            "note": note,
        }
        with open(HISTORY_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def read_history(benchmark: str | None = None) -> list[dict]:
    """Read back the history, optionally filtered to one benchmark name."""
    if not HISTORY_PATH.exists():
        return []
    out = []
    with open(HISTORY_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if benchmark is None or entry.get("benchmark") == benchmark:
                out.append(entry)
    return out


def trend(benchmark: str, metric_key: str) -> list[tuple[float, float]]:
    """Return [(timestamp, value), ...] for one metric across history, for
    dashboards/trend charts."""
    points = []
    for entry in read_history(benchmark):
        value = entry.get("metrics", {}).get(metric_key)
        if isinstance(value, (int, float)):
            points.append((entry["timestamp"], value))
    return points
