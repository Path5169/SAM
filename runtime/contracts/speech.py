"""runtime.contracts.speech: the boundary the Voice Runtime is built
against.

Stated plainly: no component in this application (see components/) performs
speech-to-text or text-to-speech. actuation's media_engine controls
playback (play/pause/volume/etc.) but that is not microphone capture
or speaker synthesis. There is no STT/TTS engine anywhere to wire to.

SpeechEngine is therefore a real Protocol with a real, working default
implementation (NullSpeechEngine) that does the honest thing: reports
itself unavailable, and turns any transcribe/synthesize call into a
clear "no speech engine configured" result rather than a fabricated
transcript or silently-dropped audio. VoiceRuntime (runtime.voice)
is fully built and wired
against this Protocol -- swapping in a real engine (a local
SR/TTS library, or a cloud STT/TTS API) is a one-class addition under
runtime/voice/engines/, not a VoiceRuntime change.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(slots=True)
class TranscriptionResult:
    text: str
    confidence: float | None
    is_final: bool
    available: bool = True
    detail: str = ""


@dataclass(slots=True)
class SynthesisResult:
    """audio_bytes is None for engines that play audio directly
    (device-local TTS) rather than returning a buffer for the caller
    to stream; callers must check for None rather than assume bytes.
    """
    audio_bytes: bytes | None
    mime_type: str | None
    available: bool = True
    detail: str = ""


@runtime_checkable
class SpeechEngine(Protocol):
    """What runtime.voice.runtime.VoiceRuntime depends on. Implement
    this against a real recognizer/synthesizer to give SAM working
    voice I/O; until then, NullSpeechEngine (below) keeps the rest of
    the voice runtime (mode state machine, session wiring, Presentation
    push_voice() calls) fully exercised and testable.
    """

    def is_available(self) -> bool: ...

    async def transcribe(self, audio_chunk: bytes, *, sample_rate: int = 16000) -> TranscriptionResult: ...

    async def synthesize(self, text: str, *, voice: str | None = None) -> SynthesisResult: ...

    def detect_wake_word(self, audio_chunk: bytes, *, wake_word: str) -> bool: ...


class NullSpeechEngine:
    """Honest default: always reports unavailable, never fabricates a
    transcript or audio. Matches the pattern used elsewhere in this
    codebase for optional/degraded dependencies (e.g.
    core/scheduler's psutil-absent handling) -- a real, working object
    whose health_check()/is_available() tells the truth, instead of a
    stub that pretends to succeed.
    """

    DETAIL = "no speech engine configured: voice runtime is wired but no STT/TTS backend is plugged in (see runtime.contracts.speech)"

    def is_available(self) -> bool:
        return False

    async def transcribe(self, audio_chunk: bytes, *, sample_rate: int = 16000) -> TranscriptionResult:
        return TranscriptionResult(text="", confidence=None, is_final=True, available=False, detail=self.DETAIL)

    async def synthesize(self, text: str, *, voice: str | None = None) -> SynthesisResult:
        return SynthesisResult(audio_bytes=None, mime_type=None, available=False, detail=self.DETAIL)

    def detect_wake_word(self, audio_chunk: bytes, *, wake_word: str) -> bool:
        return False
