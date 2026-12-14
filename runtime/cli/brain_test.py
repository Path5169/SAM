"""runtime.cli.brain_test: `python sam.py --brain-test`.

The narrowest path to "talk to Brain from a terminal": boots the
application + runtime exactly once via the one real composition root
(runtime.orchestrator.bootstrap.start_runtime -- the same function
every other mode and main.py itself call), then hands control straight
to a TerminalInterface. Never imports runtime.ui_bridge.server, so no
WebSocket socket is ever opened, and never touches context.voice_runtime
beyond the fact that start_runtime() always constructs one -- this
mode's terminal loop calls only context.chat.handle_text(), the same
single entry point ChatRuntime documents as its "User 'Hi SAM' ->
Brain -> Response" path.

Honest scope note: start_runtime() has one real composition root
(application.composition.compose.compose_application()), which composes every component,
not just Brain -- there is no "Brain-only" application in this codebase,
and inventing a second, partial composition path here would be exactly
the "duplicated logic" the brief this module implements says not to
create. "Brain-only" in this mode therefore means: every component is
composed and birthed (unavoidable -- Brain itself depends on several
of them), but only Brain is ever called, and neither voice capture nor
the WebSocket server is ever started.
"""
from __future__ import annotations

import logging
from pathlib import Path

from ..orchestrator.bootstrap import start_runtime, stop_runtime
from .event_logger import VerboseEventLogger
from .terminal import TerminalInterface

logger = logging.getLogger("sam.cli.brain_test")


async def run_brain_test(*, application_root: Path | str | None = None, verbose: bool = True) -> None:
    print("Booting SAM (brain-test mode: terminal <-> Brain only -- voice and the WebSocket server are not started)...")
    context = await start_runtime(application_root=application_root)
    print(f"Application composed: {len(context.application.adapters)} components online.")
    _kg = getattr(context.application, "knowledge_graph", None)
    _kams = getattr(context.application, "kams_controller", None)
    if _kg:
        print(f"Knowledge Graph: {_kg.health_detail()}")
    if _kams:
        print("KAMS Controller: active (type 'Learn <topic>' or use /learn)")
    print("Hint: /kg for graph stats, /learn <topic> to start learning, /help for all commands.")

    event_logger = VerboseEventLogger() if verbose else None
    if event_logger is not None:
        event_logger.attach(context.router)

    terminal = TerminalInterface(context)
    try:
        await terminal.run()
    finally:
        if event_logger is not None:
            event_logger.detach(context.router)
        print("Shutting down...")
        await stop_runtime(context)
        print("Done.")
