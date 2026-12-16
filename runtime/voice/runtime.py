"""runtime.voice.runtime: the Voice Runtime.

    "Hey SAM" -> Speech Recognition -> Brain -> Response -> Text To Speech

Implements the real parts of that pipeline: mode switching
(push-to-talk / continuous / wake-word), per-session VoiceState,
push_voice() calls (a permanent no-op now that presentation_system
has been removed -- see runtime.contracts.application.get_presentation_push_api)
at every phase transition, and
handing a finalized transcript to ChatRuntime.handle_voice_transcript()
-- the exact same Brain.think() path text chat uses, so a voice turn
and a typed turn are indistinguishable to Brain and to conversation
history.

The recognition/synthesis steps themselves run through SpeechEngine
(runtime.contracts.speech) -- see that module's docstring for why this
boundary exists rather than a fabricated STT/TTS implementation.
NullSpeechEngine is the default; this runtime is fully exercised and
testable against it, and a real engine drops in without any change
here.

Full-duplex / barge-in (Phase 7): the "think + speak" work for one
turn (PROCESSING -> Brain.think() -> SPEAKING -> synthesize()) runs as
a tracked asyncio.Task per session (`_active_turn`), not as a plain
awaited call. Any new audio arriving for that session while the task
is still running -- in continuous mode, wake-word mode, or via a fresh
push-to-talk press -- cancels it via interrupt() before starting the
new turn. This is the same mechanism either way SAM is interrupted:
"Sam, stop" arriving as a fresh utterance and a raw push-to-talk press
both go through interrupt(); there is no separate
"stop command" parser. Cancellation is cooperative asyncio
(Task.cancel()), so it unwinds at the next await point inside
Brain.think()/engine.synthesize() -- it cannot stop a synchronous,
non-yielding section mid-instruction, which is the same limitation
asyncio.Task.cancel() always has.
"""
from __future__ import annotations

import asyncio
import base64
import logging

from ..chat.runtime import ChatRuntime
from ..contracts.application import ApplicationCompositionLike, get_presentation_push_api
from ..contracts.speech import SpeechEngine
from ..events.router import EventRouter
from ..interaction.input_processing import normalize_voice_transcript
from ..models.events import RuntimeEvent, RuntimeEventKind
from ..models.voice import VoiceMode, VoicePhase, VoiceTranscript
from ..session.manager import SessionManager

logger = logging.getLogger("runtime.voice")

# Upper bound for a fast-path tool call. Past this the Brain takes over;
# a voice command that takes longer than this is no longer "fast".
_FAST_INTENT_TIMEOUT_S = 8.0


def _namehint_from_mime_type(mime_type: str | None) -> str | None:
    """Maps a SynthesisResult.mime_type (e.g. "audio/mpeg" from
    LocalSpeechEngine's edge-tts path, "audio/wav" from its pyttsx3
    fallback) to the short-extension namehint
    pygame.mixer.music.load(fileobj, namehint) expects. Returns None
    for an unrecognized/missing mime type, in which case the caller
    falls back to letting pygame attempt format auto-detection (which
    works for some formats from a file path, but not reliably from an
    in-memory buffer for all formats -- see the call site's comment).
    """
    if not mime_type:
        return None
    mapping = {
        "audio/mpeg": "mp3",
        "audio/mp3": "mp3",
        "audio/wav": "wav",
        "audio/x-wav": "wav",
        "audio/wave": "wav",
        "audio/ogg": "ogg",
        "audio/flac": "flac",
    }
    return mapping.get(mime_type.lower())


class VoiceRuntime:
    def __init__(
        self,
        application: ApplicationCompositionLike,
        sessions: SessionManager,
        router: EventRouter,
        chat: ChatRuntime,
        engine: SpeechEngine,
        *,
        wake_word: str = "hey sam",
    ) -> None:
        self._application = application
        self._sessions = sessions
        self._router = router
        self._chat = chat
        self.engine = engine
        self.wake_word = wake_word
        # session_id -> the asyncio.Task running this session's current
        # think()+speak() turn, so a new utterance can interrupt it.
        # Plain dict, not weak-referenced: entries are removed in the
        # task's own done-callback, so lifetime is bounded by the turn,
        # not by session lifetime.
        self._active_turn: dict[str, asyncio.Task] = {}
        # Sessions with no WS client to play VOICE_AUDIO events for
        # them (i.e. ServerMicrophoneListener's own server-local
        # session -- see enable_local_playback()) get audio played
        # through this process's own speakers instead. Empty set = the
        # normal case (a websocket-connected client session, which
        # plays the VOICE_AUDIO event's bytes itself); the server must
        # never also play it locally, or the user hears it twice.
        self._local_playback_sessions: set[str] = set()

    def enable_local_playback(self, session_id: str) -> None:
        """Opt a session into server-side local audio playback (via
        pygame, if installed) for any SynthesisResult.audio_bytes its
        turns produce. Intended exclusively for sessions with no
        websocket-connected client to play audio for them --
        ServerMicrophoneListener calls this for its own session in
        start(). Never call this for an ordinary connection-handled
        session: a connected WS client plays VOICE_AUDIO events
        itself, so enabling this too would play every response twice.
        """
        self._local_playback_sessions.add(session_id)

    def disable_local_playback(self, session_id: str) -> None:
        self._local_playback_sessions.discard(session_id)

    async def set_mode(self, session_id: str, mode: VoiceMode) -> None:
        session = self._sessions.require(session_id)
        was_off = session.voice.mode == VoiceMode.OFF
        session.voice.mode = mode
        session.voice.phase = VoicePhase.IDLE if mode != VoiceMode.OFF else VoicePhase.IDLE
        session.voice.engine_available = self.engine.is_available()
        session.voice.engine_detail = (
            "engine ready" if session.voice.engine_available
            else getattr(self.engine, "DETAIL", "speech engine unavailable")
        )
        await self._publish_voice_state(session_id)
        if mode == VoiceMode.OFF:
            await self.interrupt(session_id, reason="voice_mode_off")
            await self._router.publish(RuntimeEvent(
                kind=RuntimeEventKind.CONVERSATION_ENDED, session_id=session_id, payload={},
            ))
        elif was_off:
            await self._router.publish(RuntimeEvent(
                kind=RuntimeEventKind.CONVERSATION_STARTED, session_id=session_id, payload={"mode": mode.value},
            ))

    async def push_to_talk_start(self, session_id: str) -> None:
        session = self._sessions.require(session_id)
        if session.voice.mode != VoiceMode.PUSH_TO_TALK:
            session.voice.mode = VoiceMode.PUSH_TO_TALK
        await self.interrupt(session_id, reason="push_to_talk_start")
        await self._set_phase(session_id, VoicePhase.LISTENING)

    async def push_to_talk_stop(self, session_id: str, audio_chunk: bytes) -> VoiceTranscript | None:
        await self._set_phase(session_id, VoicePhase.TRANSCRIBING)
        return await self._run_turn(session_id, self._transcribe_and_dispatch(session_id, audio_chunk))

    async def continuous_audio_chunk(self, session_id: str, audio_chunk: bytes) -> VoiceTranscript | None:
        """For continuous mode: caller streams chunks; runtime decides
        when a chunk represents a complete utterance is left to the
        SpeechEngine (TranscriptionResult.is_final) since only the
        engine's own VAD/segmentation logic can know that -- runtime
        does not invent endpointing logic on top of a Null engine that
        has none.

        Full duplex: if SAM is currently speaking (or still thinking)
        for this session, incoming audio here means the user started
        talking over it -- barge in before processing this chunk, same
        as a push-to-talk press does.
        """
        session = self._sessions.require(session_id)
        if session.voice.mode not in (VoiceMode.CONTINUOUS, VoiceMode.WAKE_WORD):
            return None
        if session.voice.phase in (VoicePhase.SPEAKING, VoicePhase.PROCESSING):
            await self.interrupt(session_id, reason="barge_in")
        await self._set_phase(session_id, VoicePhase.LISTENING)
        return await self._run_turn(
            session_id, self._transcribe_and_dispatch(session_id, audio_chunk, only_if_final=True, gate=True),
        )

    async def wake_word_audio_chunk(self, session_id: str, audio_chunk: bytes) -> bool:
        session = self._sessions.require(session_id)
        if session.voice.mode != VoiceMode.WAKE_WORD:
            return False
        if session.voice.phase == VoicePhase.SPEAKING:
            # Wake word heard while SAM is talking is itself a barge-in
            # signal even before any transcript exists -- stop speaking
            # immediately rather than waiting for transcription to
            # finish proving the user said something.
            await self.interrupt(session_id, reason="wake_word_during_speech")
        detected = self.engine.detect_wake_word(audio_chunk, wake_word=self.wake_word)
        if detected:
            await self._router.publish(RuntimeEvent(
                kind=RuntimeEventKind.NOTICE, session_id=session_id,
                payload={"notice": f"wake word detected ({self.wake_word!r})", "level": "info"},
            ))
            await self._set_phase(session_id, VoicePhase.WAKE_DETECTED)
            await self._set_phase(session_id, VoicePhase.LISTENING)
        return detected

    async def interrupt(self, session_id: str, *, reason: str = "user_requested") -> bool:
        """Cancels this session's in-flight think()/speak() turn, if
        any, and publishes VOICE_INTERRUPTED. Returns True if a turn
        was actually running and got cancelled, False if there was
        nothing to interrupt (a harmless no-op, not an error -- callers
        like set_mode()/push_to_talk_start() call this unconditionally
        on every entry rather than checking first).
        """
        task = self._active_turn.get(session_id)
        if task is None or task.done():
            return False

        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("interrupted turn raised during cancellation, session=%s", session_id)

        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.VOICE_INTERRUPTED, session_id=session_id, payload={"reason": reason},
        ))
        await self._set_phase(session_id, VoicePhase.INTERRUPTED)
        await self._set_phase(session_id, VoicePhase.IDLE)
        return True

    async def stop(self) -> None:
        """Graceful shutdown for the whole runtime (not one session --
        see interrupt() for that). Added 2026-07-03: runtime.orchestrator.
        bootstrap.stop_runtime() has always called
        `await context.voice_runtime.stop()` unconditionally, but this
        method didn't exist -- every shutdown hit AttributeError, caught
        and logged as "voice runtime stop failed" by stop_runtime()'s own
        try/except, so it never crashed the shutdown sequence but never
        actually cleaned anything up either.

        Two real consequences of the gap this closes:
          1. Any in-flight per-session turn task in _active_turn (a
             Brain.think() + engine.synthesize() pair, see class
             docstring) was left to the interpreter to tear down instead
             of being cancelled, same as interrupt() does per-session.
          2. LocalSpeechEngine.close() (runtime/voice/engines/local_engine.py)
             releases native resources -- the loaded Whisper model, the
             pyttsx3 TTS engine, the Porcupine wake-word handle -- and
             was never called from anywhere in the codebase. Harmless for
             a run-once-then-exit process (OS reclaims everything), real
             for repeated compose/birth/shutdown cycles in one process
             (tests, hot-reload, a supervisor that restarts SAM without
             restarting the interpreter).
        """
        for session_id, task in list(self._active_turn.items()):
            if task.done():
                continue
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("active turn raised during stop(), session=%s", session_id)
        self._active_turn.clear()
        self._local_playback_sessions.clear()

        close = getattr(self.engine, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.warning("speech engine close() raised (non-fatal)", exc_info=True)

    async def speak(self, session_id: str, text: str) -> bytes | None:
        """Drives TTS for a given text and reports SPEAKING phase
        around it. Returns audio bytes if the engine returns a buffer
        (None for device-local engines that play directly -- see
        runtime.contracts.speech.SynthesisResult).

        Cancellation-safe: if this coroutine is cancelled mid-synthesis
        (via interrupt()), the SPEAKING phase is left set rather than
        forced back to IDLE here -- interrupt() itself drives the
        INTERRUPTED -> IDLE transition once cancellation completes, so
        a listener never sees a spurious IDLE flash before INTERRUPTED.
        """
        await self._set_phase(session_id, VoicePhase.SPEAKING)
        result = await self.engine.synthesize(text)

        if result.available and result.audio_bytes:
            import os
            local_speaker = (
                session_id in self._local_playback_sessions
                or (os.name == "nt" and os.environ.get("SAM_TTS_OUTPUT", "speaker") != "client")
            )
            if local_speaker:
                await self._play_audio_locally(session_id, result.audio_bytes, result.mime_type)
            else:
                # WS-connected session: no server-local speaker to
                # play through, so ship the bytes to the client over
                # the websocket for it to play itself ("voice_audio"
                # message, see protocol.py). Base64 because the wire
                # format here is plain JSON (runtime.ui_bridge.protocol),
                # not a binary frame type.
                await self._router.publish(RuntimeEvent(
                    kind=RuntimeEventKind.VOICE_AUDIO, session_id=session_id,
                    payload={
                        "audio": base64.b64encode(result.audio_bytes).decode("ascii"),
                        "mimeType": result.mime_type,
                    },
                ))

        await self._set_phase(session_id, VoicePhase.IDLE)
        if not result.available:
            await self._router.publish(RuntimeEvent(
                kind=RuntimeEventKind.NOTICE, session_id=session_id,
                payload={"notice": result.detail, "level": "error"},
            ))
        elif result.detail == "pyttsx3 local speaker":
            await self._router.publish(RuntimeEvent(
                kind=RuntimeEventKind.NOTICE, session_id=session_id,
                payload={"notice": "Voice played through the local speaker", "level": "info"},
            ))
        return result.audio_bytes

    async def _play_audio_locally(self, session_id: str, audio_bytes: bytes, mime_type: str | None) -> None:
        """Plays synthesized audio through this process's own speakers,
        for sessions with no browser client to play it for them (see
        enable_local_playback()). Runs the actual blocking pygame
        mixer calls in a thread so the event loop -- and therefore
        interrupt()'s ability to cancel this turn -- stays responsive.
        Cancellable: if this task is cancelled mid-playback (a barge-in
        arrived), playback is stopped immediately rather than left
        running to completion in the background.
        """
        try:
            await asyncio.to_thread(self._play_audio_locally_sync, audio_bytes, mime_type)
        except asyncio.CancelledError:
            await asyncio.to_thread(self._stop_local_playback_sync)
            raise
        except Exception:
            logger.warning("local audio playback failed (non-fatal)", exc_info=True)

    def _play_audio_locally_sync(self, audio_bytes: bytes, mime_type: str | None) -> None:
        import io

        import pygame  # type: ignore

        if not pygame.mixer.get_init():
            pygame.mixer.init()
        sound_buffer = io.BytesIO(audio_bytes)
        namehint = _namehint_from_mime_type(mime_type)
        # namehint matters, not a defensive nicety: pygame.mixer.music.load()
        # on a bare file-like object can raise "Module format not
        # recognized" for in-memory MP3 specifically -- the exact format
        # LocalSpeechEngine's primary TTS path (edge-tts) produces -- even
        # though loading the identical bytes from a real .mp3 file on disk
        # works fine (see pygame/pygame#2407). Passing namehint is the
        # documented fix (pygame.mixer.music.load(fileobj, "mp3")).
        if namehint:
            pygame.mixer.music.load(sound_buffer, namehint)
        else:
            pygame.mixer.music.load(sound_buffer)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.wait(50)

    def _stop_local_playback_sync(self) -> None:
        try:
            import pygame  # type: ignore
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
        except Exception:
            logger.debug("error stopping local playback during cancellation", exc_info=True)

    async def _run_turn(self, session_id: str, coro) -> VoiceTranscript | None:
        """Wraps a transcribe-then-respond coroutine in a tracked,
        cancellable Task so interrupt() has something to cancel. Only
        one turn per session runs at a time by construction: callers
        already call interrupt() before reaching here when a prior turn
        might still be in flight (continuous_audio_chunk,
        push_to_talk_start), so _active_turn is never overwritten while
        live except in that already-interrupted case.
        """
        task = asyncio.ensure_future(coro)
        self._active_turn[session_id] = task

        def _clear(_: asyncio.Task) -> None:
            if self._active_turn.get(session_id) is task:
                del self._active_turn[session_id]

        task.add_done_callback(_clear)

        try:
            return await task
        except asyncio.CancelledError:
            return None

    async def _transcribe_and_dispatch(self, session_id: str, audio_chunk: bytes, *, only_if_final: bool = False, gate: bool = False) -> VoiceTranscript | None:
        from ..diagnostics.tracer import trace_stt_result, trace_tts, trace_tts_result, trace_voice_event, trace_error

        trace_voice_event("audio received for transcription", session_id, bytes=len(audio_chunk))
        logger.debug("[STT] transcribing %d bytes session=%s", len(audio_chunk), session_id)

        result = await self.engine.transcribe(audio_chunk)
        session = self._sessions.require(session_id)
        session.voice.last_transcript = result.text or session.voice.last_transcript

        if not result.available:
            trace_error("STT", RuntimeError(result.detail), session_id)
            logger.warning("[STT][ERROR] transcription unavailable: %s session=%s", result.detail, session_id)
            await self._set_phase(session_id, VoicePhase.ERROR)
            await self._router.publish(RuntimeEvent(
                kind=RuntimeEventKind.NOTICE, session_id=session_id,
                payload={"notice": result.detail, "level": "warning"},
            ))
            await self._set_phase(session_id, VoicePhase.IDLE)
            return None

        trace_stt_result(result.text, result.confidence, result.is_final, session_id)
        logger.debug("[STT] result=%r is_final=%s conf=%s", result.text[:80], result.is_final, result.confidence)

        transcript = VoiceTranscript.new(session_id, result.text, confidence=result.confidence, is_final=result.is_final)
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.VOICE_TRANSCRIPT, session_id=session_id,
            payload={"transcript": result.text, "confidence": result.confidence, "isFinal": result.is_final},
        ))
        await self._push_to_presentation(session_id, phase="transcribing", transcript=result.text, confidence=result.confidence)

        if only_if_final and not result.is_final:
            return transcript
        if not result.text.strip():
            await self._set_phase(session_id, VoicePhase.IDLE)
            return transcript

        command_text = result.text
        if gate:
            # Always-on mic path: a loudness trigger is not proof that the user
            # addressed SAM. Drop noise hallucinations and speech without the
            # wake word instead of answering them.
            from .transcript_gate import evaluate
            verdict = evaluate(
                result.text, result.confidence,
                wake_mode=(session.voice.mode == VoiceMode.WAKE_WORD),
                wake_word=self.wake_word,
            )
            if not verdict.accepted:
                logger.info("[VOICE-GATE] ignored %r (conf=%s): %s", result.text[:80], result.confidence, verdict.reason)
                await self._set_phase(session_id, VoicePhase.IDLE)
                return transcript
            command_text = verdict.text

        await self._set_phase(session_id, VoicePhase.PROCESSING)

        fast_match = await self._try_fast_intent(command_text)
        if fast_match is not None:
            trace_tts(fast_match.confirmation, session_id)
            logger.debug("[FAST-PATH] %r -> %s session=%s", result.text[:60], fast_match.signal_type, session_id)
            tts_bytes = await self.speak(session_id, fast_match.confirmation)
            trace_tts_result(tts_bytes, None, True, session_id)
            await self._set_phase(session_id, VoicePhase.IDLE)
            return transcript

        input_event = normalize_voice_transcript(session_id, command_text, confidence=result.confidence)
        output = await self._chat.handle_voice_transcript(session_id, input_event)

        trace_tts(output.text, session_id)
        logger.debug("[TTS] synthesizing: %r session=%s", output.text[:60], session_id)
        tts_bytes = await self.speak(session_id, output.text)
        trace_tts_result(tts_bytes, None, True, session_id)
        logger.debug("[OUTPUT] voice response delivered session=%s", session_id)

        return transcript

    async def _try_fast_intent(self, text: str):
        """Media/app control commands ("pause", "close spotify", ...)
        bypass Brain.think() entirely: matched here, then executed through
        the live ToolRegistry (the same authorized path every other tool
        uses), and confirmed with a short canned reply. Returns the
        FastIntentMatch only after the tool call actually succeeded, so a
        confirmation is never spoken for an action that did not happen.
        Returns None -- meaning the utterance goes to the Brain as normal
        -- when nothing matched, no tool backs the intent, the registry is
        unavailable, the call was denied/needs approval, or it failed or
        timed out. Never raises (except cancellation, so barge-in works).
        """
        from .fast_intent import match_fast_intent, resolve_tool_call

        match = match_fast_intent(text)
        if match is None:
            return None
        call = resolve_tool_call(match)
        if call is None:
            return None

        components = getattr(self._application, "agent_system_components", None) or {}
        registry = components.get("registry")
        if registry is None:
            return None

        tool_name, kwargs = call
        try:
            await asyncio.wait_for(registry.invoke(tool_name, **kwargs), timeout=_FAST_INTENT_TIMEOUT_S)
        except Exception:
            logger.info("fast-path %s did not complete; falling back to Brain", tool_name, exc_info=True)
            return None
        return match

    async def _set_phase(self, session_id: str, phase: VoicePhase) -> None:
        session = self._sessions.require(session_id)
        session.voice.phase = phase
        await self._publish_voice_state(session_id)
        await self._push_to_presentation(session_id, phase=phase.value)

    async def _publish_voice_state(self, session_id: str) -> None:
        session = self._sessions.require(session_id)
        await self._router.publish(RuntimeEvent(
            kind=RuntimeEventKind.VOICE_STATE_CHANGED, session_id=session_id,
            payload={"voice": session.voice.to_dict()},
        ))

    async def _push_to_presentation(self, session_id: str, *, phase: str, transcript: str | None = None, confidence: float | None = None) -> None:
        push_api = get_presentation_push_api(self._application)
        if push_api is None:
            return
        try:
            await push_api.push_voice(phase=phase, transcript=transcript, confidence=confidence)
        except Exception:
            logger.debug("presentation push_voice failed (non-fatal)", exc_info=True)
