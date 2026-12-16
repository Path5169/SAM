"""runtime.cli.headless: `python sam.py --headless` (the default mode
when no flag is given).

Starts every SAM Core subsystem -- application (Brain, Memory, cognitive
systems), runtime (sessions, event router, chat, voice), the
EventBus event bridge, and, unless disabled, the WebSocket server
-- with no frontend ever spawned by this process. "No frontend" means
this module never launches the npm/vite dev server itself; it does
not mean browsers are locked out. The WebSocket server started here,
when started, is the exact same one main.py and scripts/run_runtime.py
already serve from (runtime.ui_bridge.server.serve(), reused below,
not reimplemented) -- a browser can connect to it at any time, exactly
as designed. The only thing headless mode adds beyond plain
`python main.py` is a runtime.cli.terminal.TerminalInterface running
concurrently, in the same asyncio event loop, against the same
RuntimeContext, so a developer can converse with SAM without ever
opening a browser tab.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from ..contracts.speech import SpeechEngine
from ..models.voice import VoiceMode
from ..orchestrator.bootstrap import start_runtime, stop_runtime
from .event_logger import VerboseEventLogger
from .terminal import TerminalInterface

logger = logging.getLogger("sam.cli.headless")


def _report_ws_exit(task: asyncio.Task) -> None:
    """Surface a WebSocket server that dies while SAM keeps running."""
    if not task.cancelled() and task.exception() is not None:
        logger.error("websocket server task died: %r", task.exception())


async def run_headless(
    *,
    application_root: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8899,
    speech_engine: SpeechEngine | None = None,
    wake_word: str = "hey sam",
    enable_server_microphone_attention: bool = False,
    server_microphone_conversation_mode: VoiceMode | None = None,
    start_websocket: bool = True,
    verbose: bool = True,
) -> None:
    banner_bits = ["brain", "memory", "cognitive systems", "voice", "event bus"]
    if start_websocket:
        banner_bits.append("websocket server")
    print(f"Booting SAM (headless mode: {' + '.join(banner_bits)} -- no frontend)...")

    context = await start_runtime(
        application_root=application_root,
        speech_engine=speech_engine,
        wake_word=wake_word,
        enable_server_microphone_attention=enable_server_microphone_attention,
    )
    print(f"Application composed: {len(context.application.adapters)} components online.")

    event_logger = VerboseEventLogger() if verbose else None
    if event_logger is not None:
        event_logger.attach(context.router)

    ws_task: asyncio.Task | None = None
    local_mic_listener = None

    if start_websocket:
        from ..ui_bridge.server import serve
        ws_ready = asyncio.Event()
        ws_task = asyncio.ensure_future(serve(
            host=host, port=port, context=context,
            server_microphone_conversation_mode=server_microphone_conversation_mode,
            ready_event=ws_ready,
        ))
        # asyncio.ensure_future() only *schedules* serve() -- it does
        # not run any of its code yet. Printing "listening" here
        # unconditionally (as this used to do) is a real race: the
        # socket isn't actually bound until serve() gets a turn on
        # the event loop, which doesn't happen until this coroutine
        # yields (below, or inside terminal.run()). A client
        # connecting in that gap sees a closed connection despite the
        # "listening" message already being on screen. Waiting for
        # serve()'s own ready_event -- set only after the real bind
        # succeeds -- makes this message trustworthy.
        ready_waiter = asyncio.ensure_future(ws_ready.wait())
        done, _pending = await asyncio.wait(
            {ws_task, ready_waiter}, timeout=15, return_when=asyncio.FIRST_COMPLETED,
        )
        if ready_waiter in done:
            print(f"WebSocket server listening on ws://{host}:{port} -- a browser may connect at any time.")
        else:
            ready_waiter.cancel()
            if ws_task in done:
                # serve() ended before binding (e.g. port already in use): say so now.
                exc = None if ws_task.cancelled() else ws_task.exception()
                print(f"WARNING: WebSocket server failed to start on ws://{host}:{port}: {exc!r}")
                logger.error("websocket server task ended during startup: %r", exc)
            else:
                print(
                    f"WARNING: WebSocket server did not confirm it was listening on "
                    f"ws://{host}:{port} within 15s. Check the log above for a bind "
                    f"error (e.g. the port already being in use)."
                )
        ws_task.add_done_callback(_report_ws_exit)
    elif server_microphone_conversation_mode is not None:
        # No WebSocket requested but a server-microphone conversational
        # loop still was -- start it directly (serve() is the only
        # other caller of ServerMicrophoneListener; this mirrors it
        # exactly rather than re-deriving the start/stop sequence).
        from ..voice.server_audio import MicrophoneNotAvailableError
        from ..voice.server_listener import ServerMicrophoneListener
        local_mic_listener = ServerMicrophoneListener(context)
        try:
            await local_mic_listener.start(mode=server_microphone_conversation_mode)
            print("Server microphone always-listening loop started (no websocket).")
        except MicrophoneNotAvailableError as exc:
            logger.warning("server microphone conversational loop unavailable: %s", exc)
            local_mic_listener = None

    terminal = TerminalInterface(context)
    try:
        await terminal.run()
    finally:
        print("Shutting down...")
        if ws_task is not None:
            ws_task.cancel()
            try:
                await ws_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("websocket server task raised during shutdown")
        if local_mic_listener is not None:
            await local_mic_listener.stop()
        if event_logger is not None:
            event_logger.detach(context.router)
        await stop_runtime(context)
        print("Done.")
