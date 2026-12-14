#!/usr/bin/env python3
"""DEPRECATED: use `python sam.py --web` instead.

P1 cleanup: this script duplicated main.py/sam.py's WebSocket-server
boot path with its own separate flag set and its own separate default
port, which is exactly the kind of drift that caused the 8899/8765
port bug. `sam.py` is now the single canonical entry point for every
way of running SAM. See `python sam.py --help` or ../docs/development/ENTRYPOINTS.md.

This file forwards its (previously supported) flags to `sam.py --web`
so existing invocations keep working during migration.
"""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    print(
        "[DEPRECATED] scripts/run_runtime.py is a compatibility shim and will be removed. "
        "Use `python sam.py --web` instead.",
        file=sys.stderr,
    )

    parser = argparse.ArgumentParser(description="DEPRECATED: forwards to sam.py --web")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--application-root", default=None)
    parser.add_argument("--log-level", default=None)
    parser.add_argument("--voice-engine", choices=["null", "local"], default=None)
    parser.add_argument("--wake-word", default=None)
    parser.add_argument("--enable-server-mic-attention", action="store_true")
    parser.add_argument("--server-mic-mode", choices=["wake_word", "continuous"], default=None)
    args = parser.parse_args()

    forwarded = ["--web"]
    if args.host:
        forwarded += ["--host", args.host]
    if args.port:
        forwarded += ["--port", str(args.port)]
    if args.application_root:
        forwarded += ["--application-root", args.application_root]
    if args.log_level:
        forwarded += ["--log-level", args.log_level]
    if args.voice_engine:
        forwarded += ["--voice-engine", args.voice_engine]
    if args.wake_word:
        forwarded += ["--wake-word", args.wake_word]
    if args.enable_server_mic_attention:
        forwarded += ["--enable-server-mic-attention"]
    if args.server_mic_mode:
        forwarded += ["--server-mic-mode", args.server_mic_mode]

    sys.argv = [str(ROOT / "sam.py")] + forwarded
    runpy.run_path(str(ROOT / "sam.py"), run_name="__main__")


if __name__ == "__main__":
    main()
