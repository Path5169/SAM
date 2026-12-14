#!/usr/bin/env python3
"""SAM personal-production release gate.

This is deliberately stricter than the normal health diagnostic.  A health
check answers "can the application boot?"; this gate answers "is this source
tree internally consistent enough to ship as a personal release candidate?".

Hardware/model-dependent capabilities are reported separately and never
silently converted into a PASS.  The gate therefore remains useful on CI,
headless Linux, and development machines while still making missing voice/
semantic/model capabilities explicit.
"""
from __future__ import annotations

import argparse
import ast
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Check:
    name: str
    status: str  # PASS / WARN / FAIL
    detail: str


def _run(cmd: list[str], *, timeout: int = 120, env_updates: dict[str, str] | None = None) -> tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "capabilities") + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    if env_updates:
        env.update(env_updates)
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=timeout)
        return p.returncode, p.stdout[-12000:]
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        return 124, out + f"\nTIMEOUT after {timeout}s"


def check_compile() -> Check:
    rc, out = _run(
        [sys.executable, "-m", "compileall", "-q", "-x", r"(experiments|\.venv|node_modules|__pycache__)", "."],
        timeout=120,
    )
    return Check("Python compilation", "PASS" if rc == 0 else "FAIL", "all source files compile" if rc == 0 else out.strip())


def check_required_tree() -> Check:
    required = ["sam.py", "application", "brain", "core", "runtime", "memory", "knowledge", "agent_system",
                "capabilities/programming", "capabilities/visual", "tests/unit", "config/dependencies"]
    missing = [x for x in required if not (ROOT / x).exists()]
    return Check("Release tree", "PASS" if not missing else "FAIL",
                 "required source/test directories present" if not missing else f"missing: {', '.join(missing)}")


def check_imports() -> Check:
    code = """
import sam
from application.startup import boot, shutdown
from brain.brain import Brain
from capabilities.programming.cortex import ProgrammingCortex
from capabilities.visual import *
from runtime.diagnostics.system_health import health_check
"""
    rc, out = _run([sys.executable, "-c", code], timeout=60)
    return Check("Critical imports", "PASS" if rc == 0 else "FAIL", "critical SAM modules import" if rc == 0 else out.strip())


def check_release_defaults() -> Check:
    text = (ROOT / "config/sam_config.py").read_text(encoding="utf-8")
    bad = 'host: str = "0.0.0.0"' in text or 'os.getenv("SAM_HOST", "0.0.0.0")' in text
    return Check("Network safety default", "FAIL" if bad else "PASS",
                 "WebSocket defaults to localhost; LAN binding requires explicit configuration" if not bad else "default host is publicly bindable")


def check_unit_groups(timeout: int = 400) -> Check:
    """Run the complete unit suite once.

    The previous release gate spawned one pytest process per component. That
    duplicated interpreter/import overhead and made the gate take many minutes
    even though the root pytest configuration already handles duplicate test
    module names with importlib mode. One complete run is both faster and a
    stronger integration check because it exercises the same command users run.
    """
    started = time.monotonic()
    rc, out = _run([sys.executable, "-m", "pytest", str(ROOT / "tests/unit"), "-q"], timeout=timeout)
    elapsed = time.monotonic() - started
    if rc != 0:
        return Check("Unit test suite", "FAIL", f"pytest exit {rc} after {elapsed:.1f}s\n{out.strip()}")
    summary = next((line.strip() for line in reversed(out.splitlines()) if "passed" in line or "failed" in line), "unit suite completed")
    return Check("Unit test suite", "PASS", f"{summary} in {elapsed:.1f}s")


def check_real_task_benchmark() -> Check:
    rc, out = _run([sys.executable, "scripts/real_task_benchmark.py"], timeout=120)
    if rc != 0:
        return Check("Programming execution benchmark", "WARN", f"benchmark could not run cleanly: {out.strip()}")
    # A null backend is an honest capability limitation, not a source-code failure.
    if "Blocked by null backend : 0/" in out:
        return Check("Programming execution benchmark", "PASS", "real generation backend executed the benchmark")
    return Check("Programming execution benchmark", "WARN", "planner benchmark ran, but generation is blocked by the configured null backend")



def check_live_boot() -> Check:
    """Boot the real WebSocket runtime and prove it becomes authenticated.

    This deliberately does not invoke the full voice diagnostic. Voice/STT is
    a separate capability gate because a headless CI/release environment may
    not have microphone/Whisper dependencies. The actual launcher path still
    has its own dependency check on Windows.
    """
    port = 19000 + (os.getpid() % 1000)
    with tempfile.TemporaryDirectory(prefix="sam_release_state_") as state_dir:
        env = os.environ.copy()
        env.update({
            "SAM_DATA_DIR": state_dir,
            "SAM_LLM_BACKEND": "stub",
            "SAM_SPEECH_ENGINE": "null",
        })
        env["PYTHONPATH"] = str(ROOT / "capabilities") + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.Popen(
            [sys.executable, "sam.py", "--web", "--host", "127.0.0.1", "--port", str(port), "--voice-engine", "null"],
            cwd=ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            probe = subprocess.run(
                [sys.executable, "tools/diagnostics/wait_for_backend.py", str(port), "60"],
                cwd=ROOT, env=env, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=70,
            )
            if probe.returncode != 0:
                output = probe.stdout[-12000:]
                return Check("Live boot + authenticated WebSocket", "FAIL", output.strip() or f"backend probe exited {probe.returncode}")
            return Check("Live boot + authenticated WebSocket", "PASS", "full WebSocket runtime booted, authenticated, and reached readiness")
        except subprocess.TimeoutExpired:
            return Check("Live boot + authenticated WebSocket", "FAIL", "backend readiness probe timed out")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

def check_runtime_data_hygiene() -> Check:
    """Fail the release gate if user/machine state is sitting in the source tree."""
    forbidden = [
        ".env",
        "data/memory.db",
        "data/memory.db-wal",
        "data/memory.db-shm",
        "data/experiences.jsonl",
        "data/learned_patterns.json",
        "data/domain_stats.json",
        "data/sam/audit.jsonl",
        "data/hub_master.key",
        "data/hub_key.txt",
        "data/hub_url.txt",
        "data/paired_devices.json",
    ]
    present = [item for item in forbidden if (ROOT / item).exists()]
    return Check(
        "Runtime-data hygiene",
        "FAIL" if present else "PASS",
        ("forbidden runtime/user state present: " + ", ".join(present))
        if present else "no local secrets, conversation history, databases, or runtime logs in source tree",
    )


def check_capabilities() -> list[Check]:
    checks: list[Check] = []
    try:
        import faster_whisper  # noqa: F401
        checks.append(Check("STT dependency", "PASS", "faster-whisper importable"))
    except Exception:
        checks.append(Check("STT dependency", "WARN", "faster-whisper is not installed in this environment"))
    try:
        import sentence_transformers  # noqa: F401
        checks.append(Check("Semantic dependency", "PASS", "sentence-transformers importable"))
    except Exception:
        checks.append(Check("Semantic dependency", "WARN", "sentence-transformers is not installed; semantic fallback is active"))
    try:
        import pyttsx3  # noqa: F401
        checks.append(Check("Offline TTS dependency", "PASS", "pyttsx3 importable"))
    except Exception:
        checks.append(Check("Offline TTS dependency", "WARN", "no offline TTS backend importable"))
    return checks


def run_release_check(*, application_root: Path | None = None, run_tests: bool = True) -> int:
    global ROOT
    if application_root is not None:
        ROOT = Path(application_root).resolve()
    print("\nSAM PERSONAL PRODUCTION RELEASE CHECK")
    print("=" * 72)
    checks = [check_required_tree(), check_compile(), check_imports(), check_release_defaults(), check_runtime_data_hygiene(), check_live_boot()]
    if run_tests:
        checks.append(check_unit_groups())
        checks.append(check_real_task_benchmark())
    checks.extend(check_capabilities())

    for c in checks:
        print(f"  {'✓' if c.status == 'PASS' else '⚠' if c.status == 'WARN' else '✗'} {c.name:<34} {c.status:<4} {c.detail.splitlines()[0]}")
        if c.status == "FAIL" and "\n" in c.detail:
            for line in c.detail.splitlines()[1:8]:
                print(f"      {line}")

    failures = [c for c in checks if c.status == "FAIL"]
    warnings = [c for c in checks if c.status == "WARN"]
    print("-" * 72)
    print(f"  Result: {'FAIL' if failures else 'PASS WITH WARNINGS' if warnings else 'PASS'}")
    print(f"  Mandatory failures: {len(failures)} | capability/environment warnings: {len(warnings)}")
    print("=" * 72)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SAM personal-production release gate")
    parser.add_argument("--no-tests", action="store_true", help="skip pytest/real-task execution")
    args = parser.parse_args()
    return run_release_check(run_tests=not args.no_tests)


if __name__ == "__main__":
    raise SystemExit(main())
