"""runtime/voice/silent_context.py

Detects contexts where SAM should not speak out loud (explicit silent mode,
quiet hours, active calls/meetings, or heavy gaming/GPU sessions).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

_DEFAULT_CALL_PROCESSES = frozenset({
    "zoom.exe",
    "teams.exe",
    "ms-teams.exe",
    "webex.exe",
    "meet.exe",
})

_DEFAULT_GAME_PROCESSES = frozenset({
    "robloxplayerbeta.exe",
    "valorant.exe",
    "cs2.exe",
    "eldenring.exe",
    "cyberpunk2077.exe",
})


@dataclass(frozen=True)
class SilentContextStatus:
    silent: bool
    reasons: tuple[str, ...] = ()


def _in_quiet_hours(now: datetime, spec: str) -> bool:
    """Check HH:MM-HH:MM quiet hours window (handles overnight spans)."""
    if not spec or "-" not in spec:
        return False
    try:
        start_s, end_s = [p.strip() for p in spec.split("-", 1)]
        sh, sm = [int(x) for x in start_s.split(":", 1)]
        eh, em = [int(x) for x in end_s.split(":", 1)]
        cur = now.hour * 60 + now.minute
        start = sh * 60 + sm
        end = eh * 60 + em
        if start <= end:
            return start <= cur < end
        return cur >= start or cur < end
    except Exception:
        return False


def _running_process_names() -> set[str]:
    try:
        import psutil
        names: set[str] = set()
        for proc in psutil.process_iter(["name"]):
            n = proc.info.get("name")
            if n:
                names.add(str(n).lower())
        return names
    except Exception:
        return set()


class SilentContextDetector:
    """Evaluates whether proactive spoken output should be suppressed."""

    def __init__(
        self,
        *,
        call_processes: Iterable[str] = _DEFAULT_CALL_PROCESSES,
        game_processes: Iterable[str] = _DEFAULT_GAME_PROCESSES,
    ) -> None:
        self.explicit_silent: bool = os.environ.get("SAM_SILENT_MODE", "0") in ("1", "true", "True")
        self.quiet_hours: str = os.environ.get("SAM_QUIET_HOURS", "")
        self.call_processes = frozenset(p.lower() for p in call_processes)
        self.game_processes = frozenset(p.lower() for p in game_processes)

    def check(self, *, now: datetime | None = None, process_names: set[str] | None = None) -> SilentContextStatus:
        reasons: list[str] = []
        if self.explicit_silent or os.environ.get("SAM_SILENT_MODE", "0") in ("1", "true", "True"):
            reasons.append("explicit_silent_mode")

        cur_now = now or datetime.now()
        qh = os.environ.get("SAM_QUIET_HOURS", self.quiet_hours)
        if _in_quiet_hours(cur_now, qh):
            reasons.append(f"quiet_hours({qh})")

        procs = process_names if process_names is not None else _running_process_names()
        if procs & self.call_processes:
            reasons.append("active_call_or_meeting")
        if procs & self.game_processes:
            reasons.append("active_gaming_session")

        return SilentContextStatus(silent=bool(reasons), reasons=tuple(reasons))
