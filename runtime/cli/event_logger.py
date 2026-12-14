"""runtime.cli.event_logger: verbose, tagged terminal logging for the
RuntimeEvents flowing through the EventRouter while a CLI mode
(headless / brain-test / voice-test) is running.

This is a second EventRouter.subscribe_all() handler, exactly like the
one runtime.ui_bridge.connection.ConnectionHandler.open() registers to
fan every event out over a browser's WebSocket -- it does not replace,
intercept, or compete with that handler. Both can be (and, in
headless mode, both are) attached to the same EventRouter at once, so
a developer watching the terminal sees the same event stream a
connected browser tab receives, not a separate parallel logging path
that could drift from what the browser actually sees.

Tag vocabulary -- [BRAIN], [MEMORY], [VOICE], [STT], [TTS],
[WEBSOCKET], [HEALTH], [RUNTIME], [NOTICE] -- is derived from
RuntimeEventKind and, for voice, from the VoicePhase carried in
VOICE_STATE_CHANGED payloads (see runtime.models.voice.VoicePhase),
not invented ad hoc per call site.
"""
from __future__ import annotations

import sys
from typing import IO

from ..models.events import RuntimeEvent, RuntimeEventKind
from ..models.voice import VoicePhase

# VoicePhase -> a one-line, already-tagged description. IDLE is
# omitted deliberately: VoiceRuntime returns to IDLE after every other
# phase (see runtime/voice/runtime.py's _set_phase() call sites), so
# printing it every time would be the single highest-frequency, least
# informative line in the whole log -- every other phase transition
# already tells the developer what just happened.
_VOICE_PHASE_LINES: dict[str, str] = {
    VoicePhase.WAKE_DETECTED.value: "[VOICE] Wake word detected",
    VoicePhase.LISTENING.value: "[VOICE] Listening",
    VoicePhase.TRANSCRIBING.value: "[STT] Transcribing",
    VoicePhase.PROCESSING.value: "[BRAIN] Processing utterance",
    VoicePhase.SPEAKING.value: "[TTS] Speaking response",
    VoicePhase.INTERRUPTED.value: "[VOICE] Interrupted",
    VoicePhase.ERROR.value: "[VOICE] Error",
}


class VerboseEventLogger:
    """attach(router) to start printing; detach(router) to stop.

    quiet_kinds lets a caller silence specific kinds outright (none
    are silenced by default -- a dev tool's whole purpose is to show
    everything that happens).
    """

    def __init__(self, *, stream: IO[str] | None = None, quiet_kinds: set[RuntimeEventKind] | None = None) -> None:
        self._stream = stream or sys.stdout
        self._quiet = quiet_kinds or set()

    def attach(self, router) -> None:
        router.subscribe_all(self._on_event)

    def detach(self, router) -> None:
        router.unsubscribe_all(self._on_event)

    # EventRouter.publish() calls handlers synchronously when they
    # return a non-coroutine (see runtime.events.router.EventRouter.publish);
    # this handler does no I/O beyond a print(), so it stays sync
    # rather than declaring `async def` for no reason.
    def _on_event(self, event: RuntimeEvent) -> None:
        if event.kind in self._quiet:
            return
        line = self._format(event)
        if line is not None:
            print(line, file=self._stream)

    def _format(self, event: RuntimeEvent) -> str | None:
        payload = event.payload
        suffix = f" (session ...{event.session_id[-8:]})" if event.session_id else ""

        if event.kind is RuntimeEventKind.THOUGHT_STARTED:
            return f"[BRAIN] Reasoning started{suffix}"
        if event.kind is RuntimeEventKind.THOUGHT_PROGRESS:
            detail = payload.get("type") or "reasoning in progress"
            return f"[BRAIN] {detail}{suffix}"
        if event.kind is RuntimeEventKind.THOUGHT_COMPLETE:
            return f"[BRAIN] Reasoning complete{suffix}"
        if event.kind is RuntimeEventKind.THOUGHT_FAILED:
            return f"[BRAIN] Reasoning failed: {payload.get('detail', '')}{suffix}"

        if event.kind is RuntimeEventKind.MEMORY_EVENT:
            detail = payload.get("type") or payload.get("channel") or "memory event"
            return f"[MEMORY] {detail}{suffix}"

        if event.kind is RuntimeEventKind.VOICE_STATE_CHANGED:
            phase = (payload.get("voice") or {}).get("phase")
            line = _VOICE_PHASE_LINES.get(phase)
            return f"{line}{suffix}" if line else None
        if event.kind is RuntimeEventKind.VOICE_TRANSCRIPT:
            text = payload.get("transcript", "")
            finality = "final" if payload.get("isFinal") else "partial"
            return f'[STT] Transcription completed ({finality}): "{text}"{suffix}'
        if event.kind is RuntimeEventKind.VOICE_INTERRUPTED:
            return f"[VOICE] Interrupted ({payload.get('reason', 'unknown')}){suffix}"
        if event.kind is RuntimeEventKind.CONVERSATION_STARTED:
            return f"[VOICE] Conversation started, mode={payload.get('mode', '?')}{suffix}"
        if event.kind is RuntimeEventKind.CONVERSATION_ENDED:
            return f"[VOICE] Conversation ended{suffix}"

        if event.kind is RuntimeEventKind.COMPONENT_HEALTH:
            return f"[HEALTH] {payload.get('type', 'component health update')}{suffix}"
        if event.kind is RuntimeEventKind.RUNTIME_STATUS:
            return f"[RUNTIME] {payload.get('type', 'status update')}{suffix}"

        if event.kind is RuntimeEventKind.CONNECTION_OPENED:
            return f"[WEBSOCKET] connection opened{suffix}"
        if event.kind is RuntimeEventKind.CONNECTION_CLOSED:
            return f"[WEBSOCKET] connection closed{suffix}"

        if event.kind in (RuntimeEventKind.MESSAGE_CREATED, RuntimeEventKind.MESSAGE_UPDATED, RuntimeEventKind.INPUT_RECEIVED):
            # Already visible as the terminal's own "You: "/"SAM: " lines
            # (see runtime.cli.terminal.TerminalInterface) -- printing it
            # again here would just duplicate what the REPL already showed.
            return None

        if event.kind is RuntimeEventKind.NOTICE:
            level = str(payload.get("level", "info")).upper()
            return f"[NOTICE:{level}] {payload.get('notice', '')}{suffix}"

        return f"[EVENT] {event.kind.value}{suffix}"
