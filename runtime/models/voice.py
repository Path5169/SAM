"""runtime.models.voice: types for the voice runtime's state machine
and the events it produces.

IMPORTANT, stated up front rather than discovered later: no component in
this application implements speech-to-text or text-to-speech. actuation
(core/actuation) executes OS-level actions -- files, terminal,
keyboard/mouse, clipboard, applications -- and has no audio engine.
push_voice(phase, transcript, amplitude, confidence) was, until
presentation_system was removed entirely (biological-metaphor
dissolution pass, 2026-09-03), a *display* sink call ("show a
waveform / show this transcript") -- never a recognizer or
synthesizer. Callers still make the same call; it is now a permanent
no-op via get_presentation_push_api() always returning None (see
runtime.contracts.application), so nothing upstream needed to change.

So: VoiceRuntime (runtime.voice.runtime) implements the real parts --
the mode state machine (push-to-talk / continuous / wake-word),
session wiring, and push_voice() calls -- against
a SpeechEngine Protocol (runtime.contracts.speech.SpeechEngine) that
the deployer supplies. Two engines ship in this package:
NullSpeechEngine (always-on, honest "not configured" responses; the
default) and a documented integration point for a real engine (e.g.
an OS-level SR/TTS library or a cloud API) -- see runtime/voice/engines/.
This is the same honesty pattern the rest of this codebase uses:
real code, clearly marked boundary, no simulated success.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .identifiers import new_id, now


class VoiceMode(str, Enum):
    OFF = "off"
    PUSH_TO_TALK = "push_to_talk"
    CONTINUOUS = "continuous"
    WAKE_WORD = "wake_word"


class VoicePhase(str, Enum):
    """The `phase` argument push_voice() forwards on to
    get_presentation_push_api() -- enumerated here for the runtime's
    own internal state machine and type safety, then `.value`'d when
    handed to push_voice(), which is now a permanent no-op (see this
    module's docstring).
    """
    IDLE = "idle"
    LISTENING = "listening"
    WAKE_DETECTED = "wake_detected"
    TRANSCRIBING = "transcribing"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    ERROR = "error"


@dataclass(slots=True)
class VoiceTranscript:
    id: str
    session_id: str
    text: str
    confidence: float | None
    is_final: bool
    created_at: float = field(default_factory=now)

    @classmethod
    def new(cls, session_id: str, text: str, *, confidence: float | None = None, is_final: bool = True) -> "VoiceTranscript":
        return cls(id=new_id("transcript"), session_id=session_id, text=text, confidence=confidence, is_final=is_final)


@dataclass(slots=True)
class VoiceState:
    session_id: str
    mode: VoiceMode = VoiceMode.OFF
    phase: VoicePhase = VoicePhase.IDLE
    last_transcript: str | None = None
    last_amplitude: float | None = None
    engine_available: bool = False
    engine_detail: str = "no speech engine configured"

    def to_dict(self) -> dict:
        return {
            "sessionId": self.session_id,
            "mode": self.mode.value,
            "phase": self.phase.value,
            "lastTranscript": self.last_transcript,
            "lastAmplitude": self.last_amplitude,
            "engineAvailable": self.engine_available,
            "engineDetail": self.engine_detail,
        }
