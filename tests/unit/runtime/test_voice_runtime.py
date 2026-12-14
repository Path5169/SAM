"""runtime.tests.test_voice_runtime: unit tests for VoiceRuntime,
using fake SpeechEngine implementations rather than the real application
or real STT/TTS libraries -- these run anywhere, fast, deterministic,
and exercise exactly the logic this work added: mode switching,
transcript dispatch into the same Brain.think() path text uses, and
full-duplex barge-in/interruption (Phase 7).

Follows this package's existing convention (see test_end_to_end.py):
plain `def test_x()` + `asyncio.run(...)` inside, not
pytest.mark.asyncio, so no pytest-asyncio dependency is introduced.

For an end-to-end check against the *real* composed application, see
test_end_to_end.py; these tests intentionally use a minimal in-memory
double application so they don't depend on every component being importable
in the test environment.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# In unit tests for voice runtime barge-in and mode switching, allow single-token transcripts
os.environ["SAM_VOICE_REQUIRE_WAKE_WORD"] = "0"
os.environ["SAM_VOICE_MIN_WORDS"] = "1"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.chat.runtime import ChatRuntime
from runtime.contracts.speech import NullSpeechEngine, SynthesisResult, TranscriptionResult
from runtime.events.router import EventRouter
from runtime.models.voice import VoiceMode, VoicePhase
from runtime.session.manager import SessionManager
from runtime.voice.runtime import VoiceRuntime


class _FakeApplication:
    """Minimal stand-in for ApplicationCompositionLike: just enough for
    ChatRuntime/VoiceRuntime to construct and for
    get_presentation_push_api() to find nothing and return None (the
    documented, tolerated case -- see contracts/application.py).
    """
    adapters: dict = {}


class _FakeBrainAdapter:
    def __init__(self, reply: str = "fake brain reply") -> None:
        self.instance = self
        self._reply = reply
        self.calls: list[str] = []

    async def think(self, user_input: str, role: str = "user"):
        self.calls.append(user_input)
        return self._reply


class _ApplicationWithBrain(_FakeApplication):
    def __init__(self, reply: str = "fake brain reply") -> None:
        self.brain_adapter = _FakeBrainAdapter(reply)
        self.adapters = {"brain": self.brain_adapter}


class _DelayedEngine:
    """Engine whose synthesize() takes a controllable amount of time,
    used to prove interrupt() actually cancels in-flight work rather
    than just setting a flag nobody checks.
    """
    def __init__(self, transcript: str = "hello sam", delay: float = 5.0) -> None:
        self.transcript = transcript
        self.delay = delay
        self.synthesize_completed = False
        self.synthesize_started = False

    def is_available(self) -> bool:
        return True

    async def transcribe(self, audio_chunk: bytes, *, sample_rate: int = 16000) -> TranscriptionResult:
        return TranscriptionResult(text=self.transcript, confidence=0.9, is_final=True, available=True, detail="fake")

    async def synthesize(self, text: str, *, voice: str | None = None) -> SynthesisResult:
        self.synthesize_started = True
        await asyncio.sleep(self.delay)
        self.synthesize_completed = True
        return SynthesisResult(audio_bytes=b"fake", mime_type="audio/mpeg", available=True, detail="fake")

    def detect_wake_word(self, audio_chunk: bytes, *, wake_word: str) -> bool:
        return False


def _build(engine, reply: str = "fake brain reply"):
    application = _ApplicationWithBrain(reply)
    sessions = SessionManager()
    router = EventRouter()
    chat = ChatRuntime(application, sessions, router)
    voice = VoiceRuntime(application, sessions, router, chat, engine, wake_word="hey sam")
    events: list[str] = []
    router.subscribe_all(lambda e: events.append(e.kind.value))
    return sessions, voice, events


def test_set_mode_transitions_and_publishes_conversation_started():
    sessions, voice, events = _build(NullSpeechEngine())
    session = sessions.create()

    async def run():
        await voice.set_mode(session.id, VoiceMode.CONTINUOUS)
        assert session.voice.mode == VoiceMode.CONTINUOUS
        assert session.voice.phase == VoicePhase.IDLE
        assert "conversation_started" in events

        await voice.set_mode(session.id, VoiceMode.OFF)
        assert "conversation_ended" in events

    asyncio.run(run())


def test_push_to_talk_round_trip_uses_same_brain_path_as_text():
    """The core architectural guarantee this whole task rests on:
    a voice transcript reaches Brain.think() through the exact same
    call ChatRuntime.handle_text() uses -- not a parallel path.
    """
    engine = _DelayedEngine(transcript="what time is it", delay=0.0)
    sessions, voice, events = _build(engine, reply="it is noon")
    session = sessions.create()

    async def run():
        await voice.set_mode(session.id, VoiceMode.PUSH_TO_TALK)
        await voice.push_to_talk_start(session.id)
        assert session.voice.phase == VoicePhase.LISTENING

        transcript = await voice.push_to_talk_stop(session.id, b"fake-audio-bytes")
        assert transcript is not None
        assert transcript.text == "what time is it"

        # Same application.adapters["brain"].think() ChatRuntime.handle_text uses.
        assert session.conversation.messages[-1].content == "it is noon"
        assert session.voice.phase == VoicePhase.IDLE

        # Voice turns are tagged distinctly from text turns in history,
        # even though they share the exact same Brain.think() call --
        # modality is metadata about the turn, not a different pipeline.
        from runtime.models.chat import InputModality
        user_msg = next(m for m in session.conversation.messages if m.role.value == "user")
        assert user_msg.modality == InputModality.VOICE
        assert user_msg.content == "what time is it"

    asyncio.run(run())


def test_barge_in_cancels_in_flight_speech_promptly():
    """Phase 7: 'SAM: Opening YouTube... / User: Sam stop.' New audio
    arriving during SPEAKING must cancel the in-flight turn quickly,
    not after synthesize() finishes on its own.
    """
    engine = _DelayedEngine(transcript="opening youtube for you", delay=5.0)
    sessions, voice, events = _build(engine)
    session = sessions.create()

    async def run():
        await voice.set_mode(session.id, VoiceMode.CONTINUOUS)

        turn = asyncio.ensure_future(voice.continuous_audio_chunk(session.id, b"turn1"))
        # Let it reach SPEAKING (synth has started, is mid-sleep).
        for _ in range(50):
            await asyncio.sleep(0.01)
            if engine.synthesize_started:
                break
        assert engine.synthesize_started is True
        assert session.voice.phase == VoicePhase.SPEAKING

        loop = asyncio.get_event_loop()
        start = loop.time()
        interrupted = await voice.interrupt(session.id, reason="test")
        elapsed = loop.time() - start

        assert interrupted is True
        assert elapsed < 1.0, f"interrupt() took {elapsed}s, should cancel almost immediately"
        assert engine.synthesize_completed is False, "synthesize() should have been cancelled, not run to completion"
        assert "voice_interrupted" in events
        assert session.voice.phase == VoicePhase.IDLE

        await asyncio.wait_for(turn, timeout=1.0)

    asyncio.run(run())


def test_audio_arriving_mid_speech_auto_barges_in():
    """Same as above, but via the automatic path: a fresh utterance
    arriving through continuous_audio_chunk while SAM is still
    speaking should interrupt on its own, no separate caller-side
    'is SAM speaking?' check required.
    """
    engine = _DelayedEngine(transcript="t1", delay=5.0)
    sessions, voice, events = _build(engine)
    session = sessions.create()

    async def run():
        await voice.set_mode(session.id, VoiceMode.CONTINUOUS)
        turn1 = asyncio.ensure_future(voice.continuous_audio_chunk(session.id, b"turn1"))
        for _ in range(50):
            await asyncio.sleep(0.01)
            if engine.synthesize_started:
                break
        assert session.voice.phase == VoicePhase.SPEAKING

        engine.delay = 0.0  # turn2 should be fast
        engine.transcript = "t2"
        turn2 = await voice.continuous_audio_chunk(session.id, b"turn2")

        assert turn2 is not None
        assert turn2.text == "t2"
        assert "voice_interrupted" in events
        await asyncio.wait_for(turn1, timeout=1.0)

    asyncio.run(run())


def test_interrupt_is_a_safe_noop_when_nothing_is_running():
    sessions, voice, events = _build(NullSpeechEngine())
    session = sessions.create()

    async def run():
        result = await voice.interrupt(session.id, reason="nothing happening")
        assert result is False
        assert "voice_interrupted" not in events

    asyncio.run(run())


def test_engine_unavailable_reports_error_phase_then_recovers_to_idle():
    sessions, voice, events = _build(NullSpeechEngine())
    session = sessions.create()

    async def run():
        await voice.set_mode(session.id, VoiceMode.PUSH_TO_TALK)
        transcript = await voice.push_to_talk_stop(session.id, b"irrelevant")
        assert transcript is None  # NullSpeechEngine always reports unavailable
        assert session.voice.phase == VoicePhase.IDLE
        assert any(e == "notice" for e in events)

    asyncio.run(run())


def test_wake_word_during_speech_interrupts_before_detection_result_known():
    engine = _DelayedEngine(transcript="t1", delay=5.0)
    sessions, voice, events = _build(engine)
    session = sessions.create()

    async def run():
        await voice.set_mode(session.id, VoiceMode.WAKE_WORD)
        turn1 = asyncio.ensure_future(voice.continuous_audio_chunk(session.id, b"turn1"))
        for _ in range(50):
            await asyncio.sleep(0.01)
            if engine.synthesize_started:
                break
        assert session.voice.phase == VoicePhase.SPEAKING

        _ = await voice.wake_word_audio_chunk(session.id, b"some-audio")
        assert "voice_interrupted" in events  # interrupted regardless of detection result
        await asyncio.wait_for(turn1, timeout=1.0)

    asyncio.run(run())


def test_local_playback_is_opt_in_and_does_not_affect_normal_sessions():
    """enable_local_playback() must be a no-op for any session that
    hasn't explicitly opted in (the normal websocket-browser case) --
    speak() must not attempt pygame playback for them at all, since a
    browser client already plays the audio itself and double-playing
    would be a real, observable bug.
    """
    engine = _DelayedEngine(transcript="t", delay=0.0)
    sessions, voice, events = _build(engine)
    session = sessions.create()

    async def run():
        await voice.set_mode(session.id, VoiceMode.PUSH_TO_TALK)
        # Never called enable_local_playback for this session.
        assert session.id not in voice._local_playback_sessions
        audio = await voice.speak(session.id, "hello")
        # speak() still returns the bytes (for a browser to play) --
        # local playback path was simply never entered.
        assert audio == b"fake"

    asyncio.run(run())


def test_enable_disable_local_playback_toggles_membership():
    sessions, voice, events = _build(NullSpeechEngine())
    session = sessions.create()

    voice.enable_local_playback(session.id)
    assert session.id in voice._local_playback_sessions

    voice.disable_local_playback(session.id)
    assert session.id not in voice._local_playback_sessions

    # Disabling twice (e.g. double-stop) must not raise.
    voice.disable_local_playback(session.id)


def test_namehint_from_mime_type_maps_engine_output_formats():
    """Regression test for a real bug found during the production-
    readiness audit: pygame.mixer.music.load() on an in-memory file
    object can raise 'Module format not recognized' for MP3 bytes
    specifically (the exact format edge-tts produces) unless a
    namehint is supplied (see pygame/pygame#2407). mime_type was being
    threaded through _play_audio_locally's call chain but never
    actually used until this fix.
    """
    from runtime.voice.runtime import _namehint_from_mime_type

    assert _namehint_from_mime_type("audio/mpeg") == "mp3"  # LocalSpeechEngine's edge-tts path
    assert _namehint_from_mime_type("audio/wav") == "wav"   # LocalSpeechEngine's pyttsx3 fallback path
    assert _namehint_from_mime_type(None) is None
    assert _namehint_from_mime_type("audio/totally-unknown") is None


if __name__ == "__main__":
    # Allow running this file directly with plain python3 in
    # environments without pytest installed -- mirrors how this whole
    # suite was hand-verified during development (see
    # docs/architecture/ARCHITECTURE.md's Validation section).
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
