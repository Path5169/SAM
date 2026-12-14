"""runtime.core.controller: RuntimeOrchestrator -- the central runtime
controller the spec asks for ("Start application / Stop application / Manage
lifecycle / Connect components / Monitor health / Route events").

A thin, stateful wrapper around runtime.orchestrator.bootstrap's
start_runtime()/stop_runtime() functions. The functions in bootstrap
are the actual composition root (free functions are easier to test and
to call from a script, a server's startup hook, or a REPL); this class
exists for callers (e.g. ui_bridge's server process) that want one
object to hold onto, start once, query health on, and stop once,
rather than threading a RuntimeContext through by hand.
"""
from __future__ import annotations

import logging
from pathlib import Path

from ..contracts.speech import SpeechEngine
from ..diagnostics.health import application_health_summary
from ..diagnostics.reports import runtime_report
from ..orchestrator.bootstrap import start_runtime, stop_runtime
from ..orchestrator.context import RuntimeContext

logger = logging.getLogger("runtime.core")


class RuntimeOrchestrator:
    """Owns at most one RuntimeContext at a time. Not a singleton by
    enforcement -- nothing stops a caller from constructing two -- but
    every runtime subsystem (chat, voice, sessions, event router) is
    scoped to the RuntimeContext one instance produces, so two
    instances are two fully independent runtimes, which is correct if
    e.g. a test harness wants an isolated one.
    """

    def __init__(self) -> None:
        self._context: RuntimeContext | None = None

    @property
    def context(self) -> RuntimeContext:
        if self._context is None:
            raise RuntimeError("RuntimeOrchestrator not started; call await start() first")
        return self._context

    @property
    def is_running(self) -> bool:
        return self._context is not None and self._context.running

    async def start(
        self,
        *,
        application_root: Path | str | None = None,
        speech_engine: SpeechEngine | None = None,
        wake_word: str = "hey sam",
    ) -> RuntimeContext:
        if self._context is not None and self._context.running:
            logger.warning("start() called while already running; returning existing context")
            return self._context
        self._context = await start_runtime(application_root=application_root, speech_engine=speech_engine, wake_word=wake_word)
        return self._context

    async def stop(self) -> None:
        if self._context is None or not self._context.running:
            logger.warning("stop() called while not running; no-op")
            return
        await stop_runtime(self._context)

    def health(self) -> dict:
        return application_health_summary(self.context.application)

    def report(self):
        return runtime_report(self.context)
