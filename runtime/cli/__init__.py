"""runtime.cli: the terminal client -- SAM's second optional client,
alongside runtime.ui_bridge (the WebSocket/browser client).

Neither package contains application, Brain, Memory, or Voice logic.
Both are thin drivers against the same composition root
(runtime.orchestrator.bootstrap.start_runtime/stop_runtime) and the
same runtime subsystems (ChatRuntime, VoiceRuntime, EventRouter,
ServerMicrophoneListener) ui_bridge already drives for a browser:

    Browser tab  <-> runtime.ui_bridge (WebSocket)   <-\\
                                                          >- RuntimeContext -> application (Brain, Memory, ...)
    Terminal     <-> runtime.cli       (stdin/stdout) <-/

sam.py (the SAM_ROOT entry point) is the only caller of this package's
top-level run_*() coroutines; nothing inside components/, integration/, or
runtime/{chat,voice,orchestrator,ui_bridge} imports from runtime.cli,
so a terminal session can never become a dependency of application
correctness -- exactly the same one-way relationship ui_bridge already
has with the rest of runtime.
"""
from __future__ import annotations

from .brain_test import run_brain_test
from .diagnostics_cli import run_diagnostic
from .event_logger import VerboseEventLogger
from .headless import run_headless
from .terminal import TerminalInterface
from .voice_test import run_voice_test

__all__ = [
    "TerminalInterface",
    "VerboseEventLogger",
    "run_brain_test",
    "run_diagnostic",
    "run_headless",
    "run_voice_test",
]
