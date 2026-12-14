"""
training/weekly_pipeline/collect.py

Reads one week's worth of conversation turns. Expects append-only JSONL
files in `conversation_log_dir`, one turn per line, shape:

    {"ts": "2026-09-01T10:22:00+05:30", "role": "user"|"assistant",
     "text": "...", "conversation_id": "..."}

This is intentionally source-agnostic: point it at wherever SAM logs
live turns, or at the output of a ChatGPT-export importer. If your
actual log format differs, adjust `_parse_line` -- everything downstream
only depends on RawTurn.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(slots=True)
class RawTurn:
    ts: datetime
    role: str
    text: str
    conversation_id: str


def _parse_line(line: str) -> RawTurn | None:
    import json
    line = line.strip()
    if not line:
        return None
    obj = json.loads(line)
    return RawTurn(
        ts=datetime.fromisoformat(obj["ts"]),
        role=obj["role"],
        text=obj["text"],
        conversation_id=obj.get("conversation_id", "unknown"),
    )


def collect_week(log_dir: Path, since: datetime, until: datetime) -> list[RawTurn]:
    """Returns all turns with since <= ts < until, across every *.jsonl
    file in log_dir (non-recursive; add .rglob if you nest by month/etc)."""
    turns: list[RawTurn] = []
    if not log_dir.exists():
        return turns
    for f in sorted(log_dir.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                turn = _parse_line(line)
            except Exception:
                continue  # malformed line -> skip, don't crash the whole run
            if turn and since <= turn.ts < until:
                turns.append(turn)
    return turns
