"""runtime.tests.test_cli: unit tests for runtime.cli (the terminal
client), using fake RuntimeContext/ChatRuntime/EventRouter doubles
rather than the real application -- these run anywhere, fast and
deterministic, mirroring this package's existing convention (see
test_voice_runtime.py's own docstring): plain `def test_x()` +
asyncio.run(...) inside, not pytest.mark.asyncio.

Does not exercise runtime.cli.headless/voice_test/diagnostics_cli's
run_*() orchestration functions themselves -- those call
start_runtime() against the *real* composed application (Node.js + every
component's own dependencies), exactly the gap test_end_to_end.py already
documents and skips around for the rest of this suite. What's tested
here is everything in runtime.cli that is real, independent logic:
VerboseEventLogger's RuntimeEventKind -> tag formatting, and
TerminalInterface's REPL loop (prompt/response framing, exit
commands, runtime-command passthrough, error survival).
"""
from __future__ import annotations

import asyncio
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.cli.event_logger import VerboseEventLogger
from runtime.cli.terminal import TerminalInterface
from runtime.events.router import EventRouter
from runtime.interaction.output_processing import OutputEvent, OutputKind, notification
from runtime.models.events import RuntimeEvent, RuntimeEventKind
from runtime.session.manager import SessionManager



# VerboseEventLogger


def _published_lines(events: list[RuntimeEvent]) -> list[str]:
    buf = io.StringIO()
    router = EventRouter()
    log = VerboseEventLogger(stream=buf)
    log.attach(router)

    async def run() -> None:
        for e in events:
            await router.publish(e)

    asyncio.run(run())
    log.detach(router)
    return [line for line in buf.getvalue().splitlines() if line]


def test_brain_lifecycle_events_get_brain_tag():
    lines = _published_lines([
        RuntimeEvent(kind=RuntimeEventKind.THOUGHT_STARTED, session_id="sess_abc123456789"),
        RuntimeEvent(kind=RuntimeEventKind.THOUGHT_COMPLETE, session_id="sess_abc123456789"),
    ])
    assert len(lines) == 2
    assert lines[0].startswith("[BRAIN] Reasoning started")
    assert lines[1].startswith("[BRAIN] Reasoning complete")


def test_thought_failed_includes_detail():
    lines = _published_lines([
        RuntimeEvent(kind=RuntimeEventKind.THOUGHT_FAILED, session_id="s1", payload={"detail": "boom"}),
    ])
    assert lines == ["[BRAIN] Reasoning failed: boom (session ...s1)"]


def test_voice_phase_transitions_map_to_distinct_tags():
    def state_event(phase: str) -> RuntimeEvent:
        return RuntimeEvent(kind=RuntimeEventKind.VOICE_STATE_CHANGED, session_id="s1", payload={"voice": {"phase": phase}})

    lines = _published_lines([
        state_event("wake_detected"),
        state_event("transcribing"),
        state_event("processing"),
        state_event("speaking"),
        state_event("idle"),  # deliberately silent -- see event_logger.py's _VOICE_PHASE_LINES docstring
    ])
    tags = [line.split("]")[0] + "]" for line in lines]
    assert tags == ["[VOICE]", "[STT]", "[BRAIN]", "[TTS]"]
    assert "Wake word detected" in lines[0]
    assert "Speaking response" in lines[3]


def test_voice_transcript_event_is_tagged_stt_with_text():
    lines = _published_lines([
        RuntimeEvent(
            kind=RuntimeEventKind.VOICE_TRANSCRIPT, session_id="s1",
            payload={"transcript": "hello sam", "isFinal": True, "confidence": 0.9},
        ),
    ])
    assert len(lines) == 1
    assert lines[0].startswith("[STT] Transcription completed (final): \"hello sam\"")


def test_connection_events_are_tagged_websocket():
    lines = _published_lines([
        RuntimeEvent(kind=RuntimeEventKind.CONNECTION_OPENED, session_id="s1"),
        RuntimeEvent(kind=RuntimeEventKind.CONNECTION_CLOSED, session_id="s1"),
    ])
    assert lines == ["[WEBSOCKET] connection opened (session ...s1)", "[WEBSOCKET] connection closed (session ...s1)"]


def test_message_events_are_suppressed_to_avoid_duplicating_repl_output():
    lines = _published_lines([
        RuntimeEvent(kind=RuntimeEventKind.MESSAGE_CREATED, session_id="s1", payload={}),
        RuntimeEvent(kind=RuntimeEventKind.MESSAGE_UPDATED, session_id="s1", payload={}),
    ])
    assert lines == []


def test_quiet_kinds_silences_specific_kinds():
    buf = io.StringIO()
    router = EventRouter()
    log = VerboseEventLogger(stream=buf, quiet_kinds={RuntimeEventKind.MEMORY_EVENT})
    log.attach(router)

    asyncio.run(router.publish(RuntimeEvent(kind=RuntimeEventKind.MEMORY_EVENT, session_id="s1", payload={"type": "stored interaction"})))
    asyncio.run(router.publish(RuntimeEvent(kind=RuntimeEventKind.THOUGHT_STARTED, session_id="s1")))
    log.detach(router)

    lines = [l for l in buf.getvalue().splitlines() if l]
    assert lines == ["[BRAIN] Reasoning started (session ...s1)"]


def test_detach_stops_further_logging():
    buf = io.StringIO()
    router = EventRouter()
    log = VerboseEventLogger(stream=buf)
    log.attach(router)
    log.detach(router)

    asyncio.run(router.publish(RuntimeEvent(kind=RuntimeEventKind.THOUGHT_STARTED, session_id="s1")))
    assert buf.getvalue() == ""


def test_unknown_kind_falls_back_to_generic_event_tag():
    lines = _published_lines([RuntimeEvent(kind=RuntimeEventKind.RUNTIME_STATUS, session_id="s1", payload={})])
    assert lines == ["[RUNTIME] status update (session ...s1)"]



# TerminalInterface


class _FakeChatRuntime:
    """Records every call; returns a canned OutputEvent (or routes
    "/status"-shaped input identically to ChatRuntime's own runtime
    commands -- see runtime/chat/runtime.py -- since TerminalInterface
    must not know or care that a command was special-cased; that
    branch lives entirely inside ChatRuntime).
    """

    def __init__(self, reply: str = "Hello sir. How can I help you?") -> None:
        self.calls: list[tuple[str, str]] = []
        self._reply = reply
        self.should_raise = False

    async def handle_text(self, session_id: str, text: str) -> OutputEvent:
        self.calls.append((session_id, text))
        if self.should_raise:
            raise RuntimeError("brain.think() raised")
        if text == "/status":
            return notification(session_id, "1/1 components healthy")
        return OutputEvent(id="out_1", session_id=session_id, kind=OutputKind.TEXT_RESPONSE, text=self._reply)


class _FakeContext:
    def __init__(self, chat: _FakeChatRuntime) -> None:
        self.sessions = SessionManager()
        self.chat = chat


def _scripted_input(lines: list[str]):
    it = iter(lines)

    def _read(_prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError
    return _read


def test_terminal_round_trip_calls_chat_and_prints_reply():
    chat = _FakeChatRuntime(reply="Hello sir. How can I help you?")
    context = _FakeContext(chat)
    out = io.StringIO()
    term = TerminalInterface(context, read_line=_scripted_input(["hello sam", "/exit"]), print_fn=lambda *a: print(*a, file=out))

    asyncio.run(term.run())

    assert chat.calls == [(term.session_id, "hello sam")]
    printed = out.getvalue()
    assert "You: " not in printed  # the prompt itself is read_line's argument, never printed by TerminalInterface
    assert "SAM: Hello sir. How can I help you?" in printed
    assert "Terminal session ended." in printed


def test_terminal_creates_a_real_session_visible_to_session_manager():
    chat = _FakeChatRuntime()
    context = _FakeContext(chat)
    term = TerminalInterface(context, read_line=_scripted_input(["/exit"]), print_fn=lambda *a: None)

    asyncio.run(term.run())

    assert term.session_id is not None
    assert context.sessions.get(term.session_id) is not None
    assert context.sessions.get(term.session_id).client_meta == {"transport": "terminal"}


def test_quit_is_also_accepted_as_an_exit_command():
    chat = _FakeChatRuntime()
    context = _FakeContext(chat)
    term = TerminalInterface(context, read_line=_scripted_input(["/quit"]), print_fn=lambda *a: None)
    asyncio.run(term.run())
    assert chat.calls == []  # /quit must never reach ChatRuntime.handle_text()


def test_blank_lines_are_skipped_without_calling_chat():
    chat = _FakeChatRuntime()
    context = _FakeContext(chat)
    term = TerminalInterface(context, read_line=_scripted_input(["   ", "", "hi", "/exit"]), print_fn=lambda *a: None)
    asyncio.run(term.run())
    assert chat.calls == [(term.session_id, "hi")]


def test_eof_ends_the_loop_cleanly():
    chat = _FakeChatRuntime()
    context = _FakeContext(chat)
    out = io.StringIO()
    term = TerminalInterface(context, read_line=_scripted_input([]), print_fn=lambda *a: print(*a, file=out))
    asyncio.run(term.run())
    assert "Terminal session ended." in out.getvalue()


def test_runtime_command_passes_through_to_chat_runtime_unmodified():
    """/status (and /clear, /history, /help, /new) are not
    terminal-level commands -- TerminalInterface forwards them to
    ChatRuntime.handle_text() exactly like any other text, and
    ChatRuntime itself is what special-cases them (see
    runtime/interaction/input_processing.py's RUNTIME_COMMANDS).
    """
    chat = _FakeChatRuntime()
    context = _FakeContext(chat)
    out = io.StringIO()
    term = TerminalInterface(context, read_line=_scripted_input(["/status", "/exit"]), print_fn=lambda *a: print(*a, file=out))
    asyncio.run(term.run())
    assert chat.calls == [(term.session_id, "/status")]
    assert "1/1 components healthy" in out.getvalue()


def test_a_raised_exception_is_shown_and_does_not_crash_the_loop():
    chat = _FakeChatRuntime()
    chat.should_raise = True
    context = _FakeContext(chat)
    out = io.StringIO()
    term = TerminalInterface(context, read_line=_scripted_input(["hello", "/exit"]), print_fn=lambda *a: print(*a, file=out))
    asyncio.run(term.run())
    assert "[error]" in out.getvalue()
    assert "Terminal session ended." in out.getvalue()


if __name__ == "__main__":
    # Allow running this file directly with plain python3 -- mirrors
    # test_voice_runtime.py's own __main__ block.
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_") and callable(obj)]
    failures = []
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:
            failures.append((t.__name__, exc))
            print(f"FAIL {t.__name__}: {exc!r}")
    if failures:
        print(f"\n{len(failures)} failed, {len(tests) - len(failures)} passed")
        sys.exit(1)
    print(f"\nall {len(tests)} passed")
