"""Persistent Background Runtime Supervisor for SAM Desktop.

Keeps SAM running reliably across crashes and reboots, monitors Ollama
availability, writes a machine-readable heartbeat (data/runtime_heartbeat.json),
and forwards graceful shutdown signals cleanly.

Usage:
    python -m runtime.background.supervisor
    python -m runtime.background.supervisor --host 127.0.0.1 --port 8899
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SAM_ROOT = Path(__file__).resolve().parent.parent.parent
if str(SAM_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM_ROOT))

from config.app_paths import data_root
from .hardware_monitor import check_ollama_health, collect_hardware_telemetry

logger = logging.getLogger("sam.background.supervisor")


class BackgroundSupervisor:
    """Supervises the SAM backend process with crash recovery and heartbeat."""

    def __init__(
        self,
        *,
        command: list[str] | None = None,
        heartbeat_path: Path | None = None,
        min_backoff_s: float = 2.0,
        max_backoff_s: float = 60.0,
        stable_uptime_s: float = 60.0,
        poll_interval_s: float = 5.0,
        auto_start_ollama: bool = True,
    ) -> None:
        self.command = command or [sys.executable, str(SAM_ROOT / "sam.py"), "--web", "--no-health-check"]
        self.heartbeat_path = heartbeat_path or (data_root() / "data" / "runtime_heartbeat.json")
        self.min_backoff_s = min_backoff_s
        self.max_backoff_s = max_backoff_s
        self.stable_uptime_s = stable_uptime_s
        self.poll_interval_s = poll_interval_s
        self.auto_start_ollama = auto_start_ollama

        self._stop_requested = False
        self._child: subprocess.Popen[Any] | None = None
        self.restart_count = 0
        self.started_at = time.time()

    def request_stop(self) -> None:
        self._stop_requested = True

    def ensure_ollama(self) -> bool:
        ok, _, _ = check_ollama_health()
        if ok:
            return True
        if not self.auto_start_ollama:
            return False
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            logger.warning("Ollama binary not found in PATH")
            return False
        try:
            logger.info("Starting local Ollama runtime in background...")
            subprocess.Popen(
                [ollama_bin, "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            for _ in range(10):
                time.sleep(0.5)
                ok, _, _ = check_ollama_health()
                if ok:
                    logger.info("Ollama runtime is now reachable")
                    return True
        except Exception as exc:
            logger.warning("Failed to auto-start Ollama: %s", exc)
        return False

    def write_heartbeat(self, *, state: str, child_pid: int | None = None, last_exit_code: int | None = None) -> None:
        self.heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
        telemetry = collect_hardware_telemetry(include_ollama=True)
        payload = {
            "supervisor_pid": os.getpid(),
            "child_pid": child_pid,
            "state": state,
            "restart_count": self.restart_count,
            "supervisor_uptime_s": round(time.time() - self.started_at, 1),
            "last_exit_code": last_exit_code,
            "updated_at": time.time(),
            "telemetry": telemetry.to_dict(),
        }
        tmp = self.heartbeat_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.heartbeat_path)

    def _terminate_child(self) -> None:
        if self._child is None or self._child.poll() is not None:
            return
        logger.info("Gracefully stopping SAM child process (pid=%d)...", self._child.pid)
        try:
            self._child.terminate()
            self._child.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            logger.warning("SAM child did not exit in 15s; killing pid=%d", self._child.pid)
            self._child.kill()
            self._child.wait(timeout=5.0)
        except Exception as exc:
            logger.warning("Error stopping child: %s", exc)

    def run_forever(self, *, max_restarts: int | None = None) -> int:
        backoff = self.min_backoff_s
        last_exit_code: int | None = None

        while not self._stop_requested:
            self.ensure_ollama()
            launch_ts = time.time()
            logger.info("Launching SAM runtime: %s", " ".join(self.command))
            self._child = subprocess.Popen(
                self.command,
                cwd=str(SAM_ROOT),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self.write_heartbeat(state="running", child_pid=self._child.pid, last_exit_code=last_exit_code)

            while not self._stop_requested:
                rc = self._child.poll()
                if rc is not None:
                    last_exit_code = rc
                    break
                self.write_heartbeat(state="running", child_pid=self._child.pid, last_exit_code=last_exit_code)
                time.sleep(self.poll_interval_s)

            if self._stop_requested:
                self._terminate_child()
                self.write_heartbeat(state="stopped", child_pid=None, last_exit_code=0)
                return 0

            uptime = time.time() - launch_ts
            if uptime >= self.stable_uptime_s:
                backoff = self.min_backoff_s

            self.restart_count += 1
            logger.warning(
                "SAM child exited unexpectedly (rc=%s, uptime=%.1fs). Restart #%d in %.1fs...",
                last_exit_code,
                uptime,
                self.restart_count,
                backoff,
            )
            self.write_heartbeat(state="restarting", child_pid=None, last_exit_code=last_exit_code)

            if max_restarts is not None and self.restart_count > max_restarts:
                logger.error("Exceeded max_restarts=%d; supervisor exiting", max_restarts)
                self.write_heartbeat(state="failed", child_pid=None, last_exit_code=last_exit_code)
                return last_exit_code if last_exit_code is not None else 1

            slept = 0.0
            while slept < backoff and not self._stop_requested:
                step = min(0.5, backoff - slept)
                time.sleep(step)
                slept += step
            backoff = min(self.max_backoff_s, backoff * 2.0)

        self._terminate_child()
        self.write_heartbeat(state="stopped", child_pid=None, last_exit_code=last_exit_code)
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SAM Background Runtime Supervisor")
    parser.add_argument("--host", default=None, help="Bind host forwarded to sam.py --web")
    parser.add_argument("--port", type=int, default=None, help="Bind port forwarded to sam.py --web")
    parser.add_argument("--no-auto-ollama", action="store_true", help="Do not auto-start ollama serve")
    args = parser.parse_args()

    logging.basicConfig(
        level=os.environ.get("SAM_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cmd = [sys.executable, str(SAM_ROOT / "sam.py"), "--web", "--no-health-check"]
    if args.host:
        cmd.extend(["--host", args.host])
    if args.port is not None:
        cmd.extend(["--port", str(args.port)])

    sup = BackgroundSupervisor(command=cmd, auto_start_ollama=not args.no_auto_ollama)

    def _handle_sig(_signum: int, _frame: Any) -> None:
        sup.request_stop()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    return sup.run_forever()


if __name__ == "__main__":
    sys.exit(main())
