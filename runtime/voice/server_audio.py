"""runtime.voice.server_audio: a real AudioCaptureBackend
(perception/modules/auditory/auditory_module.py's own
Protocol) for server-side microphone capture, plus the always-listening
loop that drives Voice Runtime from it.

Two distinct things live here, both optional and both off unless a
deployer explicitly starts them (see runtime/voice/server_listener.py
for the loop; this module is just the capture backend + VAD tagging):

  1. SoundDeviceAuditoryBackend -- implements
     perception.modules.auditory.auditory_module.AudioCaptureBackend
     for real, so AuditoryModule (already composed into the application's
     PerceptionCore in application/composition/compose.py, but with zero
     backends attached -- see docs/architecture/ARCHITECTURE.md sec.9) has
     something real to read from. This is the *ambient attention*
     leg: every captured frame becomes a PerceptionEvent flowing to
     Brain's attention system through the existing PerceptionCore
     pipeline, exactly like any other sense. It does not transcribe
     anything and does not talk to VoiceRuntime -- that would be
     PerceptionCore's job to route, same as vision or any other sense,
     and is genuinely a separate concern from "have a conversation."

  2. A second, independent ring buffer + VAD gate
     (VoiceActivityGate) used by the always-listening conversational
     loop (server_listener.py) to decide when a chunk of audio is
     worth handing to SpeechEngine.transcribe()/detect_wake_word() at
     all -- continuous transcription of silence wastes CPU and (for a
     cloud STT) money, so a cheap local VAD gate runs first.

These two consumers (application-level attention vs. conversational
voice loop) intentionally do not share one queue: PerceptionCore's
debounce/noise-reduction pipeline is tuned for ambient perception
(see noise_reducer.py's audio_chunk=0.0 debounce note) while
the conversational loop needs raw, un-debounced PCM to feed VAD/STT
correctly. Both read from the same underlying sounddevice
InputStream via two independent callbacks, not two competing
microphone opens (only one process may hold an input device open at
once on most platforms).
"""
from __future__ import annotations

import logging
import queue
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger("runtime.voice.server_audio")


@dataclass
class MicrophoneConfig:
    sample_rate: int = 16000
    channels: int = 1
    frame_duration_ms: int = 20      # webrtcvad requires 10/20/30ms frames
    device: int | str | None = None  # sounddevice device index/name; None = system default

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate * self.frame_duration_ms / 1000)


class MicrophoneNotAvailableError(RuntimeError):
    """Raised when sounddevice (or a working input device) isn't
    available. Callers must catch this and degrade -- e.g.
    server_listener.py logs and exits its loop rather than crashing
    the whole runtime process, since the browser-mic path
    (runtime/voice/runtime.py) works completely independently of
    server-side capture.
    """


class SharedMicrophoneStream:
    """One real sounddevice.InputStream, fanned out to N independent
    consumer queues via subscribe(). Exists so AuditoryModule (ambient
    attention) and the always-listening conversational loop can both
    read live audio without each opening their own device handle.
    Lazily opened on first subscribe(); closed when the last
    subscriber unsubscribes.
    """

    _instance: "SharedMicrophoneStream | None" = None

    def __init__(self, config: MicrophoneConfig) -> None:
        self.config = config
        self._stream = None  # sounddevice.InputStream, created lazily
        self._subscribers: dict[int, Callable[[bytes], None]] = {}
        self._next_id = 0

    @classmethod
    def get(cls, config: MicrophoneConfig) -> "SharedMicrophoneStream":
        if cls._instance is None:
            cls._instance = cls(config)
        return cls._instance

    def subscribe(self, callback: Callable[[bytes], None]) -> int:
        self._ensure_open()
        sub_id = self._next_id
        self._next_id += 1
        self._subscribers[sub_id] = callback
        return sub_id

    def unsubscribe(self, sub_id: int) -> None:
        self._subscribers.pop(sub_id, None)
        if not self._subscribers:
            self._close()

    def _ensure_open(self) -> None:
        if self._stream is not None:
            return
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise MicrophoneNotAvailableError(
                "sounddevice is not installed (pip install sounddevice). "
                "Server-side microphone capture requires it; the browser-mic "
                "voice path (runtime/voice/runtime.py) is unaffected."
            ) from exc
        except OSError as exc:
            # sounddevice's Python package can be installed while its
            # native dependency (the PortAudio shared library) is not --
            # that surfaces as OSError at import time, not ImportError,
            # and is a genuinely common deployment gap (e.g. Debian/
            # Ubuntu needs `apt install libportaudio2` separately from
            # `pip install sounddevice`). Caught here so it degrades the
            # same honest way a missing Python package does, rather than
            # propagating as an unhandled native-library error.
            raise MicrophoneNotAvailableError(
                f"sounddevice is installed but its native PortAudio library is not "
                f"({exc!r}). On Debian/Ubuntu: apt install libportaudio2. "
                "The browser-mic voice path is unaffected."
            ) from exc

        def _callback(indata, frames, time_info, status) -> None:  # sounddevice callback contract
            if status:
                logger.debug("sounddevice input status: %s", status)
            pcm_bytes = bytes(indata)
            for cb in list(self._subscribers.values()):
                try:
                    cb(pcm_bytes)
                except Exception:
                    logger.exception("audio subscriber callback raised")

        try:
            self._stream = sd.RawInputStream(
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype="int16",
                blocksize=self.config.frame_samples,
                device=self.config.device,
                callback=_callback,
            )
            self._stream.start()
            logger.info(
                "microphone stream opened: rate=%d channels=%d frame_ms=%d device=%s",
                self.config.sample_rate, self.config.channels,
                self.config.frame_duration_ms, self.config.device,
            )
        except Exception as exc:
            self._stream = None
            raise MicrophoneNotAvailableError(f"failed to open input stream: {exc!r}") from exc

    def _close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                logger.debug("error closing microphone stream", exc_info=True)
            self._stream = None
            logger.info("microphone stream closed (no subscribers remain)")


def get_shared_microphone_stream(config: MicrophoneConfig) -> SharedMicrophoneStream:
    """Public accessor for the process-wide SharedMicrophoneStream
    singleton. Other modules (runtime.voice.server_listener) should
    use this rather than calling SharedMicrophoneStream.get(...)
    directly, so the singleton's access pattern has one obvious entry
    point.
    """
    return SharedMicrophoneStream.get(config)


class SoundDeviceAuditoryBackend:
    """Implements
    perception.modules.auditory.auditory_module.AudioCaptureBackend
    (duck-typed against its ABC -- see that module: read_chunk() ->
    dict | None). Wire it in with:

        from perception.modules.auditory.auditory_module import AuditoryModule
        from runtime.voice.server_audio import SoundDeviceAuditoryBackend, MicrophoneConfig

        auditory = AuditoryModule()
        auditory.attach_backend(SoundDeviceAuditoryBackend(MicrophoneConfig()))
        sensory_core.attach_module(auditory)

    See runtime/voice/server_listener.py's wire_auditory_module() for
    the documented one-call version of the above, used by
    scripts/run_runtime.py when --enable-server-mic is passed.
    """

    def __init__(self, config: MicrophoneConfig | None = None, *, queue_size: int = 50) -> None:
        self.config = config or MicrophoneConfig()
        self._queue: "queue.Queue[bytes]" = queue.Queue(maxsize=queue_size)
        self._sub_id: int | None = None
        self._frame_index = 0
        self._unavailable: bool = False  # set once subscribe() fails, so read_chunk() stops retrying at poll rate

    def _on_frame(self, pcm_bytes: bytes) -> None:
        try:
            self._queue.put_nowait(pcm_bytes)
        except queue.Full:
            # Ambient attention can tolerate dropped frames -- it is a
            # perception signal, not a transcript that must be
            # complete. Dropping the oldest-pending frame keeps this
            # backend from ever blocking the sounddevice callback
            # thread, which must return quickly.
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(pcm_bytes)
            except queue.Empty:
                pass

    def read_chunk(self) -> dict | None:
        """Called from AuditoryModule's own polling thread at ~50Hz
        (see auditory_module.py's _POLL_INTERVAL). Lazily subscribes
        to the shared microphone stream on first call rather than at
        construction, so constructing this backend (e.g. during
        compose_application()) never touches hardware -- only actually
        starting to poll does, matching ComponentRegistryAttachable.attach()'s
        own "no sensing occurs here" contract one layer up.

        If the microphone turns out to be unavailable, that failure is
        logged once (not on every subsequent ~20ms poll) and cached --
        re-raising/re-logging a full traceback at 50Hz would otherwise
        flood logs for the entire process lifetime whenever this
        backend is attached without working hardware behind it.
        """
        if self._unavailable:
            return None

        if self._sub_id is None:
            try:
                stream = get_shared_microphone_stream(self.config)
                self._sub_id = stream.subscribe(self._on_frame)
            except MicrophoneNotAvailableError:
                self._unavailable = True
                logger.warning("auditory backend: microphone unavailable; emitting no signals", exc_info=True)
                return None

        try:
            pcm_bytes = self._queue.get_nowait()
        except queue.Empty:
            return None

        self._frame_index += 1
        return {
            "sample_rate": self.config.sample_rate,
            "channels": self.config.channels,
            "duration_ms": self.config.frame_duration_ms,
            "frame_id": self._frame_index,
            "pcm16": pcm_bytes,
        }

    def close(self) -> None:
        if self._sub_id is not None:
            get_shared_microphone_stream(self.config).unsubscribe(self._sub_id)
            self._sub_id = None



# Voice activity gate (used by the conversational always-listening loop)


@dataclass
class VoiceActivityGate:
    """Wraps webrtcvad frame-by-frame, with a small rolling window so
    a single dropped/noisy frame doesn't flip speech detection on and
    off every 20ms. Falls back to an honest RMS-energy heuristic (same
    approach as LocalSpeechEngine's wake-word fallback, see
    runtime/voice/engines/local_engine.py) if webrtcvad isn't
    installed -- never raises, never silently treats everything as
    speech.
    """
    sample_rate: int = 16000
    aggressiveness: int = 2  # webrtcvad: 0 (least aggressive) - 3 (most)
    window_frames: int = 10  # ~200ms at 20ms frames
    speech_ratio_threshold: float = 0.3
    rms_fallback_threshold: float = 400.0

    _vad: object | None = field(default=None, init=False, repr=False)
    _backend_name: str = field(default="", init=False, repr=False)
    _window: list = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        try:
            import webrtcvad  # type: ignore
            self._vad = webrtcvad.Vad(self.aggressiveness)
            self._backend_name = "webrtcvad"
        except ImportError:
            self._vad = None
            self._backend_name = "rms_fallback"
            logger.info("webrtcvad not installed; VoiceActivityGate using RMS-energy fallback")

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def is_speech_frame(self, pcm16_bytes: bytes) -> bool:
        if self._vad is not None:
            try:
                return bool(self._vad.is_speech(pcm16_bytes, self.sample_rate))
            except Exception:
                logger.debug("webrtcvad raised on a frame; treating as non-speech", exc_info=True)
                return False

        import numpy as np
        if len(pcm16_bytes) < 2:
            return False
        samples = np.frombuffer(pcm16_bytes, dtype="int16").astype("float64")
        if samples.size == 0:
            return False
        rms = float(np.sqrt(np.mean(samples ** 2)))
        return rms >= self.rms_fallback_threshold

    def push(self, pcm16_bytes: bytes) -> bool:
        """Feeds one frame into the rolling window; returns the gate's
        current verdict (True = enough recent frames look like speech
        to be worth transcribing).
        """
        self._window.append(self.is_speech_frame(pcm16_bytes))
        if len(self._window) > self.window_frames:
            self._window.pop(0)
        if not self._window:
            return False
        ratio = sum(self._window) / len(self._window)
        return ratio >= self.speech_ratio_threshold

    def reset(self) -> None:
        self._window.clear()
