"""
training/weekly_pipeline/calendar_schedule.py

Pure "should the weekly pipeline run right now?" decision. No I/O, no
sleeping, no side effects -- mirrors the signals/policy split already
used in core/scheduler and core/idle_cycle in this repo, so it reads
consistently and is unit-testable the same way.

The key correctness requirement from the brief: "Sunday means actual
Sunday of that region's timezone" -- i.e. we must NOT evaluate weekday
against UTC or the machine's local clock, only against the configured
IANA timezone.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo


def week_id_for(when_local: datetime) -> str:
    """ISO week id, e.g. '2026-W36'. Used as the dedupe key for a run."""
    iso = when_local.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


@dataclass(slots=True)
class CalendarSignals:
    now_utc: datetime           # tz-aware, UTC
    timezone: str                # IANA name, e.g. "Asia/Kolkata"
    target_weekday: int          # 0=Mon .. 6=Sun
    run_after_hour: int          # local hour, 0-23
    pipeline_enabled: bool
    last_completed_week_id: str | None


@dataclass(slots=True)
class CalendarDecision:
    should_run: bool
    reason: str
    now_local: datetime
    week_id: str


def evaluate(signals: CalendarSignals) -> CalendarDecision:
    tz = ZoneInfo(signals.timezone)
    now_local = signals.now_utc.astimezone(tz)
    week_id = week_id_for(now_local)

    if not signals.pipeline_enabled:
        return CalendarDecision(False, "pipeline stopped by user", now_local, week_id)

    if now_local.weekday() != signals.target_weekday:
        return CalendarDecision(False, f"not target weekday (local weekday={now_local.weekday()})", now_local, week_id)

    if now_local.hour < signals.run_after_hour:
        return CalendarDecision(False, f"before run_after_hour ({now_local.hour} < {signals.run_after_hour})", now_local, week_id)

    if signals.last_completed_week_id == week_id:
        return CalendarDecision(False, "already ran for this week", now_local, week_id)

    return CalendarDecision(True, "target weekday, past run_after_hour, not yet run this week", now_local, week_id)
