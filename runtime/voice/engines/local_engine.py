"""Local speech engine for transcription, synthesis, and wake-word detection.

Dependencies load when a feature is used. Offline pyttsx3 handles speech by
default. Network speech requires an explicit opt-in. Blocking audio work runs
outside the event loop so the runtime can still receive messages.
"""
from __future__ import annotations

import asyncio
import io
import logging
import os
import tempfile
import wave
from pathlib import Path
from typing import Any

from ...contracts.speech import SynthesisResult, TranscriptionResult

logger = logging.getLogger("runtime.voice.engines.local")



# Audio container handling


# Audio arrives at this engine two ways:
#   1. From a WebSocket client sending a "voice_ptt_stop"/"voice_audio_chunk"
#      message (see protocol.py): a complete container blob -- historically
#      a browser MediaRecorder's audio/webm;codecs=opus output, no browser
#      client ships anymore but the wire format is unchanged -- base64-decoded
#      to raw container bytes by ConnectionHandler._decode_audio().
#   2. From the optional server-side always-listening loop
#      (runtime/voice/server_listener.py): raw 16-bit PCM mono frames
#      straight from sounddevice, no container at all.

# faster-whisper's WhisperModel.transcribe() accepts a file path, a
# file-like object, or a numpy float32 array -- it does NOT accept raw
# bytes of unknown encoding directly. ffmpeg (bundled transitively via
# faster-whisper's onnxruntime/av dependency chain) decodes whatever
# container the browser produced. Raw PCM is wrapped in a minimal WAV
# header instead of going through ffmpeg, since it's already
# uncompressed samples and doesn't need decoding -- just framing.

def _looks_like_raw_pcm16(data: bytes) -> bool:
    """Heuristic: every known container format (webm/ogg/wav/mp3) has a
    recognizable magic-byte header in its first few bytes. Raw PCM
    from sounddevice has none. This lets transcribe() accept either
    input shape from either caller without the caller having to say
    which -- it only matters here, at the one seam that needs to know.

    Each candidate header is compared against a slice of its own
    length (not one fixed-width slice) since these magic bytes are
    not all the same length -- ID3 is 3 bytes, RIFF/OggS are 4, the
    MP3 frame-sync markers are 2.
    """
    known_headers = (b"RIFF", b"OggS", b"\x1aE\xdf\xa3", b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xfa", b"\xff\xf2")
    if len(data) < 12:
        return True
    return not any(data[: len(h)] == h for h in known_headers)


def _wrap_pcm16_as_wav(pcm_bytes: bytes, *, sample_rate: int, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()



# Wake word backend selection


class _WakeWordBackend:
    """Common interface the engine drives, regardless of which real
    library backs it. Constructed once by _build_wakeword_backend();
    .process(pcm16_bytes) -> bool, matching detect_wake_word's shape
    but on a fixed frame size each backend declares via .frame_length.
    """
    frame_length: int = 0

    def process(self, pcm16_bytes: bytes) -> bool:
        raise NotImplementedError


class _PorcupineBackend(_WakeWordBackend):
    """pvporcupine: commercial-grade keyword spotting. Requires an
    AccessKey (Picovoice account, free tier available) and either a
    built-in keyword (e.g. "porcupine", "computer") or a custom
    .ppn keyword file trained for the application's actual wake word
    ("hey sam" has no built-in Porcupine keyword, so a custom .ppn is
    required for that exact phrase -- see ARCHITECTURE note in
    VOICE_IMPLEMENTATION.md for how to obtain one). Falls back to a
    built-in keyword if no custom file is configured, so the backend
    is still real and testable without a custom model.
    """

    def __init__(self, access_key: str, keyword_paths: list[str] | None, built_in_keywords: list[str]) -> None:
        import pvporcupine  # type: ignore

        if keyword_paths:
            self._porcupine = pvporcupine.create(access_key=access_key, keyword_paths=keyword_paths)
        else:
            self._porcupine = pvporcupine.create(access_key=access_key, keywords=built_in_keywords)
        self.frame_length = self._porcupine.frame_length  # samples, int16 mono

    def process(self, pcm16_bytes: bytes) -> bool:
        import struct

        frame = struct.unpack_from(f"{self.frame_length}h", pcm16_bytes)
        return self._porcupine.process(frame) >= 0

    def close(self) -> None:
        self._porcupine.delete()


class _OpenWakeWordBackend(_WakeWordBackend):
    """openwakeword: open-source, no access key required, trainable
    models. Used when pvporcupine is unavailable/unconfigured -- a
    real, free alternative rather than degrading straight to the RMS
    heuristic.
    """

    def __init__(self, model_path: str | None, threshold: float) -> None:
        from openwakeword.model import Model  # type: ignore

        self._model = (
            Model(wakeword_models=[model_path], inference_framework="onnx")
            if model_path
            else Model(inference_framework="onnx")
        )
        self._threshold = threshold
        self.frame_length = 1280  # openwakeword's expected chunk size at 16kHz

    def process(self, pcm16_bytes: bytes) -> bool:
        import numpy as np

        samples = np.frombuffer(pcm16_bytes, dtype="int16")
        scores = self._model.predict(samples)
        return any(score >= self._threshold for score in scores.values())


class _RmsEnergyFallbackBackend(_WakeWordBackend):
    """Honest last resort when neither pvporcupine nor openwakeword is
    installed/configured: NOT real keyword spotting. It detects
    "someone started speaking with enough energy to plausibly be
    addressing the mic" via simple RMS thresholding over a rolling
    window, and is explicitly documented and surfaced (via
    LocalSpeechEngine.wakeword_backend_name) as a fallback, not a
    silent pretend-success. It does not claim to recognize *which*
    word was spoken -- only that speech-level energy occurred -- so
    callers relying on it for a true "did they say the wake word"
    guarantee are told the truth via the engine's detail string.
    """

    frame_length = 480  # 30ms @ 16kHz

    def __init__(self, threshold: float = 500.0) -> None:
        import os
        # SAM_WAKE_RMS_THRESHOLD lets a noisy room raise the bar without a code change;
        # SAM_WAKE_RMS_FRAMES is how much *sustained* loud audio (30ms frames) is needed,
        # so a single clack or cough no longer opens the listening window.
        try:
            self._threshold = float(os.environ.get("SAM_WAKE_RMS_THRESHOLD", threshold))
        except ValueError:
            self._threshold = threshold
        try:
            self._required = max(1, int(os.environ.get("SAM_WAKE_RMS_FRAMES", "1")))
        except ValueError:
            self._required = 1
        self._score = 0

    def process(self, pcm16_bytes: bytes) -> bool:
        import numpy as np

        if len(pcm16_bytes) < 2:
            return False
        samples = np.frombuffer(pcm16_bytes, dtype="int16").astype("float64")
        if samples.size == 0:
            return False
        rms = float(np.sqrt(np.mean(samples ** 2)))
        if rms >= self._threshold:
            self._score += 1
        else:
            self._score = max(0, self._score - 1)
        if self._score >= self._required:
            self._score = 0
            return True
        return False


def _build_wakeword_backend(
    *,
    porcupine_access_key: str | None,
    porcupine_keyword_paths: list[str] | None,
    porcupine_built_in_keywords: list[str],
    openwakeword_model_path: str | None,
    openwakeword_threshold: float,
    rms_threshold: float,
) -> tuple[_WakeWordBackend, str]:
    """Tries real keyword-spotting engines first, in order of
    specificity, falling back honestly. Every failure is caught and
    logged at debug level -- a missing optional dependency or
    misconfigured key must not crash engine construction, only narrow
    which backend gets used (mirrors NullSpeechEngine's own
    fail-honest philosophy, just one layer further in).
    """
    if porcupine_access_key:
        try:
            backend = _PorcupineBackend(porcupine_access_key, porcupine_keyword_paths, porcupine_built_in_keywords)
            return backend, "porcupine"
        except Exception:
            logger.warning("pvporcupine configured but failed to initialize; falling back", exc_info=True)

    try:
        backend = _OpenWakeWordBackend(openwakeword_model_path, openwakeword_threshold)
        return backend, "openwakeword"
    except Exception:
        logger.debug("openwakeword not available; falling back to RMS energy backend", exc_info=True)

    return _RmsEnergyFallbackBackend(rms_threshold), "rms_energy_fallback"



# The engine


class LocalSpeechEngine:
    """Real SpeechEngine: faster-whisper STT, edge-tts/pyttsx3 TTS,
    pluggable wake-word backend. Satisfies
    runtime.contracts.speech.SpeechEngine structurally (duck-typed,
    Protocol is @runtime_checkable) -- no inheritance required, matching
    how NullSpeechEngine itself is declared.

    Construction never raises on a missing optional dependency: each
    capability degrades to "unavailable, here's why" independently, so
    e.g. STT can work with no TTS installed and vice versa, exactly
    the granularity SpeechEngine.is_available() callers (VoiceRuntime)
    already expect from result.available / result.detail.
    """

    def __init__(
        self,
        *,
        whisper_model_size: str = "base",
        whisper_device: str = "cpu",
        whisper_compute_type: str = "int8",
        tts_voice: str | None = None,
        tts_rate: str = "+4%",
        tts_volume: str = "+0%",
        porcupine_access_key: str | None = None,
        porcupine_keyword_paths: list[str] | None = None,
        porcupine_built_in_keywords: list[str] | None = None,
        openwakeword_model_path: str | None = None,
        openwakeword_threshold: float = 0.5,
        wakeword_rms_threshold: float = 500.0,
    ) -> None:
        self._whisper_model_size = whisper_model_size
        self._whisper_device = whisper_device
        self._whisper_compute_type = whisper_compute_type
        self._whisper_model: Any | None = None
        self._whisper_init_error: str | None = None
        self._whisper_lock = asyncio.Lock()

        self.tts_voice = tts_voice or os.environ.get("SAM_TTS_VOICE", "en-US-AndrewMultilingualNeural")
        self.tts_rate = tts_rate
        self.tts_volume = tts_volume
        self._pyttsx3_engine: Any | None = None
        self._pyttsx3_init_error: str | None = None
        self._tts_lock = asyncio.Lock()

        self._wakeword_backend, self.wakeword_backend_name = _build_wakeword_backend(
            porcupine_access_key=porcupine_access_key,
            porcupine_keyword_paths=porcupine_keyword_paths,
            porcupine_built_in_keywords=porcupine_built_in_keywords or ["computer"],
            openwakeword_model_path=openwakeword_model_path,
            openwakeword_threshold=openwakeword_threshold,
            rms_threshold=wakeword_rms_threshold,
        )
        self._wakeword_buffer = bytearray()

    
    # SpeechEngine protocol
    

    def is_available(self) -> bool:
        """True if at least transcription OR synthesis works -- a
        partially-degraded engine is still strictly better than
        NullSpeechEngine, and VoiceRuntime/the frontend already render
        per-capability detail via result.detail on each call, not just
        this one boolean.
        """
        return self._whisper_ready_or_loadable() or self._tts_ready_or_loadable()

    @property
    def DETAIL(self) -> str:
        """Dynamic counterpart to NullSpeechEngine.DETAIL (a fixed
        class constant there, since NullSpeechEngine is always
        unavailable for the same one reason). LocalSpeechEngine's
        unavailability reason varies by which capability failed and
        why, so this is computed from current state each time it's
        read rather than fixed at class-definition time.

        Found and fixed during the production-readiness audit: before
        this property existed, runtime.voice.runtime.VoiceRuntime
        .set_mode()'s `getattr(self.engine, "DETAIL", "speech engine
        unavailable")` silently fell through to the generic fallback
        string for any LocalSpeechEngine instance (it has no class
        attribute named DETAIL), regardless of which specific
        dependency was missing -- so a user with no optional
        dependencies installed saw only "speech engine unavailable"
        instead of e.g. "faster-whisper not installed". This property
        is the fix; VoiceRuntime itself needed no change once this
        existed, since the getattr() already does the right thing
        once the attribute is actually present.
        """
        if self.is_available():
            stt = "ready" if self._whisper_ready_or_loadable() else (self._whisper_init_error or "not ready")
            tts = "ready" if self._tts_ready_or_loadable() else (self._pyttsx3_init_error or "not ready")
            return f"LocalSpeechEngine: STT={stt}, TTS={tts}, wake-word backend={self.wakeword_backend_name}"

        stt_reason = self._whisper_init_error or "faster-whisper not installed (pip install faster-whisper)"
        tts_reason = self._pyttsx3_init_error or "pyttsx3 not installed (local TTS)"
        return f"LocalSpeechEngine unavailable: STT failed ({stt_reason}); TTS failed ({tts_reason})"

    async def transcribe(self, audio_chunk: bytes, *, sample_rate: int = 16000) -> TranscriptionResult:
        if not audio_chunk or len(audio_chunk) < 64:
            return TranscriptionResult(text="", confidence=None, is_final=True, available=True, detail="empty audio")

        try:
            model = await self._ensure_whisper_model()
        except Exception as exc:
            detail = f"faster-whisper unavailable: {exc}"
            logger.warning(detail)
            return TranscriptionResult(text="", confidence=None, is_final=True, available=False, detail=detail)

        try:
            text, confidence = await asyncio.to_thread(self._transcribe_sync, model, audio_chunk, sample_rate)
        except EOFError as exc:
            logger.debug("faster-whisper reached EOF on short/incomplete audio chunk: %r", exc)
            return TranscriptionResult(text="", confidence=None, is_final=True, available=True, detail="incomplete audio stream")
        except Exception as exc:
            if "EOFError" in type(exc).__name__ or "End of file" in str(exc):
                logger.debug("faster-whisper reached EOF on short/incomplete audio chunk: %r", exc)
                return TranscriptionResult(text="", confidence=None, is_final=True, available=True, detail="incomplete audio stream")
            logger.exception("faster-whisper transcription raised")
            return TranscriptionResult(text="", confidence=None, is_final=True, available=False, detail=f"transcription failed: {exc!r}")

        return TranscriptionResult(text=text, confidence=confidence, is_final=True, available=True, detail="faster-whisper")

    async def synthesize(self, text: str, *, voice: str | None = None) -> SynthesisResult:
        if not text or not text.strip():
            return SynthesisResult(audio_bytes=None, mime_type=None, available=True, detail="empty text")

        # A local Piper model takes priority when one has been installed.
        # The path must refer to an existing voice, so Piper never downloads
        # a model or sends the user's words anywhere.
        if os.environ.get("SAM_PIPER_MODEL"):
            try:
                piper_audio = await self._synthesize_piper(text)
                if piper_audio is not None:
                    return SynthesisResult(audio_bytes=piper_audio, mime_type="audio/wav",
                                           available=True, detail="local Piper voice")
            except Exception as exc:
                logger.warning("local Piper voice failed; using offline system voice: %s", exc)

        # Natural neural TTS via edge-tts only when explicitly opted-in via
        # SAM_ALLOW_NETWORK_TTS=1 (and not SAM_OFFLINE_ONLY=1), keeping speech local by default.
        offline_only = os.environ.get("SAM_OFFLINE_ONLY", "").strip().lower() in {"1", "true", "yes", "on"}
        allow_net = os.environ.get("SAM_ALLOW_NETWORK_TTS", "0").strip().lower() in {"1", "true", "yes", "on"}
        if not offline_only and allow_net:
            for attempt in range(2):
                edge_res = await self._synthesize_edge_tts(text, voice or self.tts_voice)
                if edge_res is not None and edge_res.available:
                    return edge_res
                if attempt == 0:
                    await asyncio.sleep(0.25)

        # A single pyttsx3 engine cannot run two save_to_file/runAndWait
        # operations concurrently (desktop chat and microphone may overlap).
        async with self._tts_lock:
            return await self._synthesize_pyttsx3_fallback(text)

    async def _synthesize_piper(self, text: str) -> bytes | None:
        import shutil
        model = Path(os.environ["SAM_PIPER_MODEL"]).expanduser()
        executable = shutil.which(os.environ.get("SAM_PIPER_BIN", "piper"))
        if not model.is_file() or not Path(str(model) + ".json").is_file() or executable is None:
            return None
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "reply.wav"
            process = await asyncio.create_subprocess_exec(
                executable, "--model", str(model), "--output_file", str(output_path),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr = await asyncio.wait_for(process.communicate(text.encode("utf-8")), timeout=22)
            except asyncio.TimeoutError:
                process.kill()
                await process.communicate()
                raise RuntimeError("local Piper synthesis timed out")
            if process.returncode != 0 or not output_path.is_file():
                raise RuntimeError(stderr.decode("utf-8", errors="replace")[-300:])
            return output_path.read_bytes()

    def detect_wake_word(self, audio_chunk: bytes, *, wake_word: str) -> bool:
        """wake_word is accepted per the Protocol's signature (matches
        NullSpeechEngine's), but real keyword-spotting backends
        (Porcupine/openwakeword) are bound to a fixed model at
        construction time, not re-targetable per call -- the same
        constraint those libraries themselves have. The configured
        backend is therefore listening for whatever it was built with
        (see LocalSpeechEngine.__init__'s porcupine_*/openwakeword_*
        kwargs); `wake_word` is honored only by the RMS fallback,
        which has no concept of a specific phrase anyway and ignores
        it identically to how it ignores everything but energy.
        """
        self._wakeword_buffer.extend(audio_chunk)
        frame_bytes = self._wakeword_backend.frame_length * 2  # int16 mono
        if frame_bytes <= 0:
            return False

        detected = False
        while len(self._wakeword_buffer) >= frame_bytes:
            frame = bytes(self._wakeword_buffer[:frame_bytes])
            del self._wakeword_buffer[:frame_bytes]
            try:
                if self._wakeword_backend.process(frame):
                    detected = True
            except Exception:
                logger.exception("wake-word backend raised; treating frame as not-detected")
        return detected

    
    # Whisper (STT)
    

    def _whisper_ready_or_loadable(self) -> bool:
        if self._whisper_model is not None:
            return True
        if self._whisper_init_error is not None:
            return False
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    async def _ensure_whisper_model(self) -> Any:
        async with self._whisper_lock:
            if self._whisper_model is not None:
                return self._whisper_model
            if self._whisper_init_error is not None:
                raise RuntimeError(self._whisper_init_error)
            try:
                self._whisper_model = await asyncio.to_thread(self._load_whisper_model_sync)
            except Exception as exc:
                self._whisper_init_error = str(exc)
                raise
            return self._whisper_model

    def _load_whisper_model_sync(self) -> Any:
        from faster_whisper import WhisperModel  # type: ignore

        return WhisperModel(
            self._whisper_model_size,
            device=self._whisper_device,
            compute_type=self._whisper_compute_type,
        )

    def _transcribe_sync(self, model: Any, audio_chunk: bytes, sample_rate: int) -> tuple[str, float | None]:
        container_bytes = (
            _wrap_pcm16_as_wav(audio_chunk, sample_rate=sample_rate)
            if _looks_like_raw_pcm16(audio_chunk)
            else audio_chunk
        )
        buf = io.BytesIO(container_bytes)
        # condition_on_previous_text=False stops Whisper looping on its own output;
        # the no-speech / log-prob thresholds make it return nothing for noise
        # instead of inventing a sentence.
        segments, info = model.transcribe(
            buf, language=None, vad_filter=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.6, log_prob_threshold=-1.0,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
        )
        texts: list[str] = []
        log_probs: list[float] = []
        for segment in segments:
            if (getattr(segment, "no_speech_prob", 0.0) or 0.0) > 0.6 \
                    and (getattr(segment, "avg_logprob", 0.0) or 0.0) < -0.8:
                continue  # almost certainly noise, not speech
            texts.append(segment.text)
            if getattr(segment, "avg_logprob", None) is not None:
                log_probs.append(segment.avg_logprob)
        text = " ".join(t.strip() for t in texts if t.strip()).strip()
        confidence = None
        if log_probs:
            import math
            avg_logprob = sum(log_probs) / len(log_probs)
            confidence = max(0.0, min(1.0, math.exp(avg_logprob)))
        return text, confidence

    
    # TTS: edge-tts (primary)
    

    async def _synthesize_edge_tts(self, text: str, voice: str) -> SynthesisResult | None:
        """Returns None (not a SynthesisResult) specifically to signal
        'fall through to pyttsx3' vs. SynthesisResult(available=False)
        which would mean 'both engines failed, stop trying' -- the
        caller (synthesize()) distinguishes the two.
        """
        try:
            import edge_tts  # type: ignore
        except ImportError:
            return None

        try:
            communicate = edge_tts.Communicate(text, voice, rate=self.tts_rate, volume=self.tts_volume)
            audio_bytes = bytearray()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_bytes.extend(chunk["data"])
            if not audio_bytes:
                logger.warning("edge-tts returned no audio bytes; falling back to pyttsx3")
                return None
            return SynthesisResult(audio_bytes=bytes(audio_bytes), mime_type="audio/mpeg", available=True, detail="edge-tts")
        except Exception as exc:
            logger.warning("edge-tts synthesis failed (%s); falling back to pyttsx3", exc)
            return None

    
    # TTS: pyttsx3 (fallback, offline, device-local playback)
    

    def _tts_ready_or_loadable(self) -> bool:
        if os.environ.get("SAM_PIPER_MODEL"):
            import shutil
            model = Path(os.environ["SAM_PIPER_MODEL"]).expanduser()
            if model.is_file() and Path(str(model) + ".json").is_file() and shutil.which(os.environ.get("SAM_PIPER_BIN", "piper")):
                return True
        if self._pyttsx3_engine is not None:
            return True
        if self._pyttsx3_init_error is not None:
            return False
        try:
            import pyttsx3  # noqa: F401
            return True
        except ImportError:
            return False

    @property
    def local_tts_backend(self) -> str:
        import shutil
        model_path = os.environ.get("SAM_PIPER_MODEL")
        if model_path:
            model = Path(model_path).expanduser()
            if model.is_file() and Path(str(model) + ".json").is_file() and shutil.which(os.environ.get("SAM_PIPER_BIN", "piper")):
                return "Piper neural voice (local)"
        return "Windows system voice (offline)" if self._tts_ready_or_loadable() else "Voice unavailable"

    async def _synthesize_pyttsx3_fallback(self, text: str) -> SynthesisResult:
        # Windows SAPI's save_to_file/runAndWait frequently never completes
        # or produces an empty WAV. This is a desktop-local assistant: send
        # speech directly to the same machine's speaker by default.
        if os.name == "nt" and os.environ.get("SAM_TTS_OUTPUT", "speaker") != "client":
            try:
                await asyncio.to_thread(self._pyttsx3_speak_sync, text)
                return SynthesisResult(audio_bytes=None, mime_type=None,
                                       available=True, detail="pyttsx3 local speaker")
            except Exception as exc:
                logger.warning("Windows local speaker failed: %s; trying WAV", exc)
        try:
            audio_bytes = await asyncio.to_thread(self._pyttsx3_synthesize_to_wav_sync, text)
            return SynthesisResult(audio_bytes=audio_bytes, mime_type="audio/wav", available=True, detail="pyttsx3 (fallback)")
        except Exception as exc:
            # On some Windows SAPI installations save_to_file() returns
            # without creating the WAV, while direct speaker output works.
            # This backend runs on the user's desktop for local SAM.
            if os.name == "nt":
                try:
                    await asyncio.to_thread(self._pyttsx3_speak_sync, text)
                    return SynthesisResult(audio_bytes=None, mime_type=None, available=True, detail="pyttsx3 local speaker")
                except Exception:
                    logger.warning("pyttsx3 direct speaker fallback failed", exc_info=True)
            detail = f"local pyttsx3 synthesis unavailable/failed: {exc!r}"
            logger.warning(detail)
            return SynthesisResult(audio_bytes=None, mime_type=None, available=False, detail=detail)

    _tts_lock: Any = None

    @classmethod
    def _get_tts_lock(cls) -> Any:
        if cls._tts_lock is None:
            import threading
            cls._tts_lock = threading.Lock()
        return cls._tts_lock

    def _pyttsx3_speak_sync(self, text: str) -> None:
        """Speak synchronously on Windows via SAPI (thread-safe) or pyttsx3."""
        with self._get_tts_lock():
            if os.name == "nt":
                try:
                    import pythoncom  # type: ignore
                    import win32com.client  # type: ignore
                    pythoncom.CoInitialize()
                    try:
                        voice = win32com.client.Dispatch("SAPI.SpVoice")
                        try:
                            rate = int(os.environ.get("SAM_TTS_RATE", "175"))
                            sapi_rate = max(-10, min(10, round((rate - 175) / 15)))
                            voice.Rate = sapi_rate
                        except (TypeError, ValueError):
                            pass
                        voice.Speak(text)
                        return
                    finally:
                        pythoncom.CoUninitialize()
                except Exception:
                    pass
            import pyttsx3  # type: ignore
            engine = pyttsx3.init()
            try:
                self._configure_pyttsx3(engine)
                engine.say(text)
                engine.runAndWait()
            finally:
                try:
                    engine.stop()
                except Exception:
                    pass

    def _pyttsx3_synthesize_to_wav_sync(self, text: str) -> bytes:
        """pyttsx3 has no in-memory buffer API -- save_to_file() is its
        only programmatic output path, so a temp file is unavoidable
        here (not a shortcut around a real in-memory option).
        """
        import pyttsx3  # type: ignore

        if self._pyttsx3_engine is None:
            self._pyttsx3_engine = pyttsx3.init()

        engine = self._pyttsx3_engine
        self._configure_pyttsx3(engine)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "speech.wav"
            engine.save_to_file(text, str(out_path))
            engine.runAndWait()
            return out_path.read_bytes()

    @staticmethod
    def _configure_pyttsx3(engine: Any) -> None:
        try:
            rate = int(os.environ.get("SAM_TTS_RATE", "175"))
            engine.setProperty("rate", max(130, min(rate, 220)))
        except (TypeError, ValueError):
            pass
        voice_id = os.environ.get("SAM_TTS_VOICE_ID")
        if voice_id:
            engine.setProperty("voice", voice_id)

    
    # Lifecycle
    

    def close(self) -> None:
        """Releases native resources (Porcupine handles, pyttsx3
        engine). Safe to call multiple times. Not part of the
        SpeechEngine Protocol (VoiceRuntime never calls it) -- intended
        for the process that constructed this engine
        (runtime.orchestrator.bootstrap / scripts/run_runtime.py) to
        call at shutdown.
        """
        close = getattr(self._wakeword_backend, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.debug("wake-word backend close() raised", exc_info=True)
        if self._pyttsx3_engine is not None:
            try:
                self._pyttsx3_engine.stop()
            except Exception:
                logger.debug("pyttsx3 engine stop() raised", exc_info=True)
