"""
training/weekly_pipeline/cli.py

    python -m training.weekly_pipeline.cli status
    python -m training.weekly_pipeline.cli stop
    python -m training.weekly_pipeline.cli start
    python -m training.weekly_pipeline.cli run-now      # force a run regardless of day
    python -m training.weekly_pipeline.cli daemon        # long-running: checks daily, forever

For real unattended weekly operation you have two options:

  1. `daemon` -- run this as a background process (systemd service / launchd
     agent / Windows Task Scheduler "at logon"). It sleeps and checks once
     a day; cheap, simple, survives the exact-hour drift of long sleep().

  2. OS-level scheduler -- e.g. `cron` entry `0 5 * * 0 python -m
     training.weekly_pipeline.cli run-now` (5am every Sunday, server's
     local time) or Windows Task Scheduler with a weekly Sunday trigger.
     Simpler and more reliable than a Python sleep loop if your laptop
     doesn't stay on. Note: if you use OS-level cron/Task Scheduler,
     set it to your OWN local time directly and you can skip
     calendar_schedule's weekday check being the only gate -- though
     leaving it in is harmless and gives you the timezone safety net if
     the OS scheduler is ever misconfigured.

Either way, "stop" just flips a flag in state.json -- the process (or
next cron fire) checks it and no-ops. It doesn't kill an in-progress
run; add a signal handler around _run_pipeline if you need hard-stop
mid-training too.
"""
from __future__ import annotations

import sys
import time

from . import state as state_mod
from .config import WeeklyPipelineConfig
from .orchestrator import check_and_run


def main() -> None:
    config = WeeklyPipelineConfig()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"

    if cmd == "status":
        st = state_mod.load_state(config.state_path)
        print(f"enabled: {st.enabled}")
        print(f"last run: {st.last_run_started} -> {st.last_run_completed} [{st.last_run_status}]")
        print(f"last week_id: {st.last_run_week_id}")

    elif cmd == "stop":
        state_mod.stop(config.state_path)
        print("pipeline stopped. It will not auto-run until you run `start`.")

    elif cmd == "start":
        state_mod.start(config.state_path)
        print("pipeline enabled. It will run the next qualifying Sunday.")

    elif cmd == "run-now":
        st = state_mod.load_state(config.state_path)
        st.last_run_week_id = None  # bypass the "already ran this week" guard
        from datetime import datetime
        from .orchestrator import _run_pipeline
        from .calendar_schedule import week_id_for
        from zoneinfo import ZoneInfo
        now_local = datetime.now(ZoneInfo(config.timezone))
        result = _run_pipeline(config, st, week_id_for(now_local), now_local)
        print(result)

    elif cmd == "daemon":
        print(f"daemon started; checking daily for target weekday={config.target_weekday} "
              f"in {config.timezone}, run after hour {config.run_after_hour}. Ctrl+C to stop.")
        while True:
            result = check_and_run(config)
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {result}")
            time.sleep(6 * 60 * 60)  # check every 6h -- cheap, and catches the window reliably

    else:
        print(f"unknown command: {cmd}")
        print("usage: status | stop | start | run-now | daemon")


if __name__ == "__main__":
    main()
