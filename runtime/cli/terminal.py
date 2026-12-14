"""runtime.cli.terminal: the interactive terminal REPL behind
`python sam.py --headless` and `python sam.py --brain-test`.

Talks to the application through exactly the call
runtime.chat.runtime.ChatRuntime.handle_text() already exposes to any
other client (see that module's docstring: "User 'Hi SAM' -> Brain ->
Response -> Chat UI"). A terminal session is a real Session
(runtime.session.manager.SessionManager), created the same way
runtime.ui_bridge.connection.ConnectionHandler.open() creates one for
a browser tab -- it is driven by stdin/stdout instead of a WebSocket,
not by a second, terminal-specific conversation pipeline. Runtime
commands (/clear, /status, /history, /help) already work here for
free, since ChatRuntime._handle_runtime_command() branches on the
input text itself, not on which transport produced it.
"""
from __future__ import annotations

import asyncio
from typing import Callable

from ..orchestrator.context import RuntimeContext

# Terminal-only commands: meaningful only to this REPL loop (there is
# no application-side or even runtime-side concept of "stop reading
# stdin"), so they are intercepted here rather than added to
# runtime.interaction.input_processing.RUNTIME_COMMANDS, which is
# reserved for commands ChatRuntime itself understands regardless of
# transport.
EXIT_COMMANDS = {"/exit", "/quit"}


class TerminalInterface:
    """One REPL loop over one Session.

    read_line is injectable (defaults to the builtin input()) so unit
    tests can drive this loop with a scripted sequence of lines
    instead of real stdin -- the same dependency-injection seam
    runtime.contracts.speech.SpeechEngine already uses to make
    VoiceRuntime testable without a real microphone.
    """

    def __init__(
        self,
        context: RuntimeContext,
        *,
        prompt: str = "You: ",
        assistant_label: str = "SAM: ",
        read_line: Callable[[str], str] | None = None,
        print_fn: Callable[..., None] = print,
    ) -> None:
        self._context = context
        self._prompt = prompt
        self._label = assistant_label
        self._read_line = read_line or input
        self._print = print_fn
        self.session_id: str | None = None

    async def run(self) -> None:
        """Runs until the user types /exit or /quit, or stdin closes
        (EOF / Ctrl-D). Does not itself shut down the runtime --
        callers (runtime.cli.headless, runtime.cli.brain_test) own
        application lifecycle, the same separation
        runtime.ui_bridge.server.serve() already keeps between
        "a connection closed" and "the application should stop running".
        """
        session = self._context.sessions.create(client_meta={"transport": "terminal"})
        self.session_id = session.id

        self._print("\nSAM Runtime Started")
        self._print("State: LISTENING")
        self._print(f"Session: {session.id}")
        self._print("Type a message and press Enter. /exit or /quit to stop.\n")

        while True:
            try:
                raw = await asyncio.to_thread(self._read_line, self._prompt)
            except EOFError:
                self._print("")
                break

            text = raw.strip()
            if not text:
                continue
            if text.lower() in EXIT_COMMANDS:
                break

            try:
                output = await self._context.chat.handle_text(session.id, text)
            except Exception as exc:  # a dev REPL must survive one bad turn, not crash the process
                self._print(f"{self._label}[error] {exc!r}")
                continue

            self._print(f"{self._label}{output.text}\n")

        self._print("Terminal session ended.")
