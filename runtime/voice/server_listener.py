"""runtime.voice.server_listener: the optional, server-side
always-listening conversational loop.

This is the piece that makes the *desktop deployment* half of the
brief real: capture -> VAD -> wake word -> VoiceRuntime -> Brain ->
speech, running continuously on the same machine the runtime process
is on, with no browser tab required. It is explicitly optional and
explicitly separate from the browser-mic path (runtime/voice/runtime.py,
serving any websocket-connected client) -- starting it does not change
or disable browser-mic voice for any connected client; both can run
at once, against the same VoiceRuntime/SpeechEngine, because every
session (browser tab or this loop's own server-local session) is
independent (see runtime.session.manager.SessionManager).

It does not reimplement VoiceRuntime's state machine, phase
transitions, websocket events, barge-in/interrupt handling, or the
Brain-calling path. It is a *driver* for VoiceRuntime: a loop that
reads real microphone frames and calls the exact same
VoiceRuntime.wake_word_audio_chunk() / continuous_audio_chunk() /
interrupt() methods runtime.ui_bridge.connection.ConnectionHandler
calls when a browser sends voice_audio_chunk/voice_interrupt frames.
Every RuntimeEvent this loop's calls produce (VOICE_STATE_CHANGED,
VOICE_TRANSCRIPT, VOICE_INTERRUPTED, MESSAGE_CREATED, ...) flows
through the same EventRouter as any other session's, so a connected
browser dashboard can observe this loop's own conversation turns
exactly as if they came from a websocket client.

Usage:

    context = await start_runtime(speech_engine=LocalSpeechEngine())
    listener = ServerMicrophoneListener(context)
    await listener.start(mode=VoiceMode.WAKE_WORD)
    ...
    await listener.stop()

Or via scripts/run_runtime.py --enable-server-mic (see that script).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from .server_audio import MicrophoneConfig, MicrophoneNotAvailableError, VoiceActivityGate, get_shared_microphone_stream
from ..models.events import RuntimeEvent, RuntimeEventKind
from ..models.voice import VoiceMode
from ..orchestrator.context import RuntimeContext

logger = logging.getLogger("runtime.voice.server_listener")


@dataclass
class _UtteranceBuffer:
    """Accumulates raw PCM frames while VoiceActivityGate says
    "speech", and hands the accumulated utterance to the engine once
    enough trailing silence has elapsed -- the same endpointing
    concern VoiceRuntime's own docstring says it deliberately does not
    invent (it leaves that to the engine via TranscriptionResult.is_final
    for the browser-chunk path, since a browser chunk is already one
    MediaRecorder take). The server mic path has no such natural
    utterance boundary -- it is a raw continuous stream -- so something
    has to decide "the user stopped talking" here, once, rather than
    inside VoiceRuntime where it would have to be invented twice.
    """
    frames: list = field(default_factory=list)
    trailing_silence_frames: int = 0
    max_trailing_silence_frames: int = 25  # ~500ms at 20ms frames before we call it done
    max_utterance_frames: int = 750         # ~15s hard cap so a stuck-open mic can't buffer forever

    def add(self, pcm_bytes: bytes, *, is_speech: bool) -> bool:
        """Returns True if this addition completes an utterance ready
        to dispatch (i.e. trailing silence threshold reached, or the
        hard cap was hit)."""
        self.frames.append(pcm_bytes)
        if is_speech:
            self.trailing_silence_frames = 0
        else:
            self.trailing_silence_frames += 1

        if len(self.frames) >= self.max_utterance_frames:
            return True
        return self.trailing_silence_frames >= self.max_trailing_silence_frames and len(self.frames) > self.trailing_silence_frames

    def drain(self) -> bytes:
        pcm = b"".join(self.frames)
        self.frames.clear()
        self.trailing_silence_frames = 0
        return pcm


class ServerMicrophoneListener:
    """Drives VoiceRuntime from a real, server-local microphone. One
    listener per RuntimeContext; uses its own dedicated Session (not
    tied to any websocket connection) so its conversation turns are
    real Sessions like any other, visible to diagnostics/health and to
    any connected browser's event stream.
    """

    def __init__(
        self,
        context: RuntimeContext,
        *,
        mic_config: MicrophoneConfig | None = None,
        wake_word: str | None = None,
    ) -> None:
        if context.voice_runtime is None:
            raise RuntimeError(
                "ServerMicrophoneListener requires context.voice_runtime; "
                "start_runtime() always constructs one (NullSpeechEngine "
                "by default), so this should not happen unless the "
                "RuntimeContext was hand-built without it."
            )
        self._context = context
        self._voice = context.voice_runtime
        self._mic_config = mic_config or MicrophoneConfig()
        self._wake_word = wake_word or self._voice.wake_word
        self._vad = VoiceActivityGate(sample_rate=self._mic_config.sample_rate)
        self._utterance = _UtteranceBuffer()
        self._speech_active = False

        self._session_id: str | None = None
        self._sub_id: int | None = None
        self._frame_queue: "asyncio.Queue[bytes]" = asyncio.Queue(maxsize=200)
        self._task: asyncio.Task | None = None
        self._mode = VoiceMode.WAKE_WORD
        self._loop: asyncio.AbstractEventLoop | None = None
        self._control_lock = asyncio.Lock()

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def enabled(self) -> bool:
        return self._task is not None and not self._task.done()

    async def set_enabled(self, enabled: bool) -> bool:
        """Open or release the actual desktop microphone on user request."""
        async with self._control_lock:
            if enabled and self._task is None:
                await self.start(mode=self._mode)
            elif not enabled and self._task is not None:
                await self.stop()
            return self._task is not None

    async def start(self, *, mode: VoiceMode = VoiceMode.WAKE_WORD) -> str:
        """Opens the microphone and starts the listening loop. Returns
        the server-local session id this loop is driving (useful for
        diagnostics/logging; nothing requires the caller to use it).
        Raises MicrophoneNotAvailableError if sounddevice or the input
        device can't be opened -- callers (scripts/run_runtime.py)
        should catch this and continue running the websocket/browser
        path, which is entirely unaffected by server-mic failing.
        """
        if self._task is not None:
            raise RuntimeError("ServerMicrophoneListener is already running")

        self._mode = mode
        self._speech_active = False
        self._vad.reset()
        self._utterance = _UtteranceBuffer()
        self._frame_queue = asyncio.Queue(maxsize=200)
        self._loop = asyncio.get_running_loop()

        session = self._context.sessions.create(client_meta={"transport": "server_microphone"})
        self._session_id = session.id
        self._voice.enable_local_playback(session.id)
        await self._voice.set_mode(session.id, mode)

        stream = get_shared_microphone_stream(self._mic_config)
        try:
            self._sub_id = stream.subscribe(self._on_frame)
        except MicrophoneNotAvailableError:
            self._context.sessions.mark_disconnected(session.id)
            raise

        self._task = asyncio.ensure_future(self._run())
        logger.info(
            "server microphone listener started: session=%s mode=%s wake_word=%r",
            session.id, mode.value, self._wake_word,
        )
        return session.id

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        if self._sub_id is not None:
            get_shared_microphone_stream(self._mic_config).unsubscribe(self._sub_id)
            self._sub_id = None
        self._loop = None

        if self._session_id is not None:
            await self._voice.interrupt(self._session_id, reason="server_listener_stopped")
            await self._voice.set_mode(self._session_id, VoiceMode.OFF)
            self._voice.disable_local_playback(self._session_id)
            self._context.sessions.mark_disconnected(self._session_id)
            logger.info("server microphone listener stopped: session=%s", self._session_id)
            self._session_id = None

    def _on_frame(self, pcm_bytes: bytes) -> None:
        """Runs on sounddevice's own callback thread (see
        _SharedMicrophoneStreamImpl._ensure_open in server_audio.py) -- must not block and
        must not touch asyncio objects directly from this thread.
        call_soon_threadsafe hands the frame to the event loop.
        """
        if self._loop is None:
            return
        try:
            self._loop.call_soon_threadsafe(self._enqueue_nowait, pcm_bytes)
        except RuntimeError:
            pass  # loop is closing/closed; drop the frame

    def _enqueue_nowait(self, pcm_bytes: bytes) -> None:
        try:
            self._frame_queue.put_nowait(pcm_bytes)
        except asyncio.QueueFull:
            try:
                self._frame_queue.get_nowait()
                self._frame_queue.put_nowait(pcm_bytes)
            except asyncio.QueueEmpty:
                pass

    async def _run(self) -> None:
        assert self._session_id is not None
        session_id = self._session_id
        try:
            while True:
                pcm_bytes = await self._frame_queue.get()

                if self._mode == VoiceMode.WAKE_WORD:
                    await self._run_wake_word_step(session_id, pcm_bytes)
                else:
                    await self._run_continuous_step(session_id, pcm_bytes)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("server microphone listener loop crashed; session=%s", session_id)
            await self._context.router.publish(RuntimeEvent(
                kind=RuntimeEventKind.NOTICE, session_id=session_id,
                payload={"notice": "server microphone listener stopped unexpectedly", "level": "error"},
            ))

    async def _run_wake_word_step(self, session_id: str, pcm_bytes: bytes) -> None:
        session = self._context.sessions.require(session_id)

        if session.voice.phase.value in ("listening", "transcribing"):
            # Already past wake-word detection for this utterance --
            # route frames into utterance accumulation instead of
            # re-running wake-word detection on speech that already
            # triggered it.
            await self._accumulate_and_maybe_dispatch(session_id, pcm_bytes)
            return

        detected = await self._voice.wake_word_audio_chunk(session_id, pcm_bytes)
        if detected:
            self._vad.reset()
            self._utterance = _UtteranceBuffer()

    async def _run_continuous_step(self, session_id: str, pcm_bytes: bytes) -> None:
        await self._accumulate_and_maybe_dispatch(session_id, pcm_bytes)

    async def _accumulate_and_maybe_dispatch(self, session_id: str, pcm_bytes: bytes) -> None:
        is_speech = self._vad.push(pcm_bytes)
        if is_speech != self._speech_active:
            self._speech_active = is_speech
            await self._context.router.publish(RuntimeEvent(
                kind=RuntimeEventKind.VOICE_STATE_CHANGED, session_id=session_id,
                payload={"voice": self._context.sessions.require(session_id).voice.to_dict(),
                         "listening": is_speech},
            ))
        utterance_complete = self._utterance.add(pcm_bytes, is_speech=is_speech)

        if not utterance_complete:
            return

        pcm = self._utterance.drain()
        self._vad.reset()
        self._speech_active = False

        if not pcm:
            return

        await self._voice.continuous_audio_chunk(session_id, pcm)

        # After a dispatched turn, wake-word mode returns to waiting
        # for the wake word again rather than treating the whole rest
        # of the stream as one continuous conversation -- that
        # distinction (re-arm vs. stay-open) is exactly what
        # VoiceMode.WAKE_WORD vs VoiceMode.CONTINUOUS already mean in
        # VoiceState, so re-applying that mode here keeps this loop
        # honest to the mode the caller asked for instead of silently
        # upgrading wake-word into continuous after the first trigger.
        if self._mode == VoiceMode.WAKE_WORD:
            await self._voice.set_mode(session_id, VoiceMode.WAKE_WORD)
