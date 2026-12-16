#!/usr/bin/env python3
"""Canonical entrypoint for SAM."""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SAM local-first personal AI companion")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnostic", action="store_true", help="Run full component and runtime health diagnostics")
    mode.add_argument("--brain-test", action="store_true", help="Run terminal <-> Brain interactive chat")
    mode.add_argument("--web", action="store_true", help="Run SAM WebSocket server for the frontend UI")
    mode.add_argument("--headless", action="store_true", help="Run headless terminal + WebSocket runtime (default)")

    parser.add_argument("--host", default="127.0.0.1", help="WebSocket bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8899, help="WebSocket bind port (default: 8899)")
    parser.add_argument("--application-root", default=None, help="Override application root directory")
    parser.add_argument("--log-level", default="INFO", help="Logging level (default: INFO)")
    parser.add_argument("--voice-engine", choices=["null", "local"], default="null", help="Speech engine backend")
    parser.add_argument("--wake-word", default="hey sam", help="Wake-word phrase")
    parser.add_argument("--enable-server-mic-attention", action="store_true", help="Enable server microphone listening")
    parser.add_argument("--server-mic-mode", choices=["wake_word", "continuous"], default=None, help="Server mic mode")
    parser.add_argument("--no-ws", action="store_true", help="Disable WebSocket server in headless mode")
    parser.add_argument("--quiet", action="store_true", help="Reduce terminal event verbosity")
    return parser


def _make_speech_engine(name: str):
    if name == "local":
        from runtime.voice.engines import LocalSpeechEngine
        return LocalSpeechEngine()
    from runtime.voice.engines import NullSpeechEngine
    return NullSpeechEngine()


def _parse_voice_mode(raw: str | None):
    if not raw:
        return None
    from runtime.models.voice import VoiceMode
    return VoiceMode(raw)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.diagnostic:
        from runtime.cli.diagnostics_cli import run_diagnostic
        return asyncio.run(
            run_diagnostic(
                application_root=args.application_root,
                host=args.host,
                port=args.port,
                wake_word=args.wake_word,
            )
        )

    if args.brain_test:
        from runtime.cli.brain_test import run_brain_test
        asyncio.run(
            run_brain_test(
                application_root=args.application_root,
                verbose=not args.quiet,
            )
        )
        return 0

    speech_engine = _make_speech_engine(args.voice_engine)
    mic_mode = _parse_voice_mode(args.server_mic_mode)

    if args.web:
        from runtime.ui_bridge.server import serve
        asyncio.run(
            serve(
                host=args.host,
                port=args.port,
                application_root=args.application_root,
                speech_engine=speech_engine,
                wake_word=args.wake_word,
                enable_server_microphone_attention=args.enable_server_mic_attention,
                server_microphone_conversation_mode=mic_mode,
            )
        )
        return 0

    from runtime.cli.headless import run_headless
    asyncio.run(
        run_headless(
            application_root=args.application_root,
            host=args.host,
            port=args.port,
            speech_engine=speech_engine,
            wake_word=args.wake_word,
            enable_server_microphone_attention=args.enable_server_mic_attention,
            server_microphone_conversation_mode=mic_mode,
            start_websocket=not args.no_ws,
            verbose=not args.quiet,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except KeyboardInterrupt:
        # asyncio.run() already cancelled the main task and ran its shutdown handlers;
        # exit quietly instead of printing a traceback.
        exit_code = 130
    raise SystemExit(exit_code)
