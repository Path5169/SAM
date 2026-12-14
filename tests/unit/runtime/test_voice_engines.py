"""runtime.tests.test_voice_engines: unit tests for
runtime.voice.engines.local_engine, scoped to the logic this code
itself owns -- container-format detection, raw-PCM-to-WAV framing,
wake-word frame buffering/backend selection, and honest degradation
when faster-whisper/edge-tts/pyttsx3 aren't installed. Does not test
faster-whisper's/edge-tts's/pyttsx3's own correctness (that's their
maintainers' job, not ours) -- only that this module calls them
correctly and never fabricates a result when they're unavailable.

Run directly with `python3 runtime/tests/test_voice_engines.py` (no
pytest required, matching test_voice_runtime.py's convention) or via
pytest if installed.
"""
from __future__ import annotations

import asyncio
import struct
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.voice.engines.local_engine import (
    LocalSpeechEngine,
    _looks_like_raw_pcm16,
    _wrap_pcm16_as_wav,
    _RmsEnergyFallbackBackend,
)


def test_container_detection_recognizes_known_headers():
    # Headers must be >= 12 bytes to clear the short-input guard (very
    # short clips are treated as raw PCM regardless of header, since a
    # container header alone with no payload isn't a meaningful clip).
    assert _looks_like_raw_pcm16(b"RIFF" + b"." * 12) is False
    assert _looks_like_raw_pcm16(b"OggS" + b"." * 12) is False
    assert _looks_like_raw_pcm16(b"\x1aE\xdf\xa3" + b"." * 12) is False  # webm/matroska EBML header
    assert _looks_like_raw_pcm16(b"ID3" + b"." * 12) is False


def test_container_detection_treats_unrecognized_bytes_as_raw_pcm():
    # 16-bit silence: no known container magic bytes.
    silence = b"\x00\x00" * 100
    assert _looks_like_raw_pcm16(silence) is True


def test_container_detection_handles_very_short_input():
    assert _looks_like_raw_pcm16(b"\x00\x01") is True
    assert _looks_like_raw_pcm16(b"") is True


def test_wrap_pcm16_as_wav_produces_a_valid_readable_wav_file():
    import io
    import numpy as np

    sample_rate = 16000
    samples = (np.sin(np.linspace(0, 10, sample_rate)) * 1000).astype("int16")
    pcm_bytes = samples.tobytes()

    wav_bytes = _wrap_pcm16_as_wav(pcm_bytes, sample_rate=sample_rate, channels=1)

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getframerate() == sample_rate
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getnframes() == len(samples)
        roundtrip = wf.readframes(wf.getnframes())
        assert roundtrip == pcm_bytes


def test_rms_fallback_backend_distinguishes_silence_from_loud_signal():
    backend = _RmsEnergyFallbackBackend(threshold=500.0)
    frame_len = backend.frame_length

    silence = struct.pack(f"<{frame_len}h", *([0] * frame_len))
    assert backend.process(silence) is False

    loud = struct.pack(f"<{frame_len}h", *([20000] * frame_len))
    assert backend.process(loud) is True


def test_engine_construction_never_raises_with_no_optional_deps_installed():
    # This is the core honesty contract: constructing LocalSpeechEngine
    # must succeed even in an environment with none of
    # faster-whisper/edge-tts/pyttsx3/pvporcupine/openwakeword
    # installed -- it degrades each capability independently rather
    # than failing construction entirely.
    engine = LocalSpeechEngine()
    assert engine.wakeword_backend_name in ("porcupine", "openwakeword", "rms_energy_fallback")


def test_transcribe_empty_audio_returns_available_empty_result_without_loading_model():
    engine = LocalSpeechEngine()

    async def run():
        result = await engine.transcribe(b"")
        assert result.available is True
        assert result.text == ""
        assert result.detail == "empty audio"
        # Must not have attempted to load a whisper model for empty input.
        assert engine._whisper_model is None

    asyncio.run(run())


def test_synthesize_empty_text_short_circuits():
    engine = LocalSpeechEngine()

    async def run():
        result = await engine.synthesize("   ")
        assert result.available is True
        assert result.audio_bytes is None
        assert result.detail == "empty text"

    asyncio.run(run())


def test_default_synthesis_never_calls_network_tts(monkeypatch):
    from runtime.contracts.speech import SynthesisResult

    monkeypatch.delenv("SAM_ALLOW_CLOUD_TTS", raising=False)
    engine = LocalSpeechEngine()

    async def prohibited(*args):
        raise AssertionError("network TTS must not run by default")

    async def local(text):
        assert text == "Hello, sir."
        return SynthesisResult(audio_bytes=b"RIFF", mime_type="audio/wav", available=True, detail="local")

    monkeypatch.setattr(engine, "_synthesize_edge_tts", prohibited)
    monkeypatch.setattr(engine, "_synthesize_pyttsx3_fallback", local)
    result = asyncio.run(engine.synthesize("Hello, sir."))
    assert result.detail == "local"


def test_detect_wake_word_buffers_partial_frames_across_calls():
    """The RMS fallback backend's frame_length is fixed; chunks smaller
    than one frame must accumulate across calls rather than being
    silently dropped or causing a struct-unpack error.
    """
    engine = LocalSpeechEngine()
    frame_bytes = engine._wakeword_backend.frame_length * 2

    half1 = b"\x00\x00" * (engine._wakeword_backend.frame_length // 2)
    half2 = b"\x00\x00" * (engine._wakeword_backend.frame_length - engine._wakeword_backend.frame_length // 2)

    # Neither half alone is a full frame; combined they are exactly one.
    assert len(half1) < frame_bytes
    result1 = engine.detect_wake_word(half1, wake_word="hey sam")
    assert result1 is False  # not enough buffered yet
    result2 = engine.detect_wake_word(half2, wake_word="hey sam")
    assert result2 is False  # now a full silent frame was processed -> not detected, but didn't crash


def test_engine_detail_property_gives_actionable_message_when_unavailable():
    """Regression test for a real bug found during the production-
    readiness audit: LocalSpeechEngine had no DETAIL attribute, so
    VoiceRuntime.set_mode()'s getattr(engine, "DETAIL", "speech engine
    unavailable") silently fell back to the generic fallback string
    instead of reporting which specific dependency was missing.
    """
    engine = LocalSpeechEngine()
    # The test must validate the unavailable-state contract, not assume the
    # test host lacks faster-whisper. CI and developer machines may have the
    # optional dependency installed. Force both capabilities into the known
    # unavailable state without loading a model or touching the network.
    engine._whisper_init_error = "simulated missing faster-whisper"
    engine._pyttsx3_init_error = "simulated missing TTS backend"
    # edge-tts is also a TTS path (_tts_ready_or_loadable checks it first), so
    # simulate it missing too; a `None` entry in sys.modules makes
    # `import edge_tts` raise ImportError even when the package is installed.
    import sys
    _saved_edge = sys.modules.get("edge_tts", _MISSING := object())
    sys.modules["edge_tts"] = None  # type: ignore[assignment]
    try:
        assert engine.is_available() is False
        detail = getattr(engine, "DETAIL", None)
    finally:
        if _saved_edge is _MISSING:
            sys.modules.pop("edge_tts", None)
        else:
            sys.modules["edge_tts"] = _saved_edge
    assert detail is not None, "LocalSpeechEngine must expose a DETAIL attribute/property"
    assert detail != "speech engine unavailable", "DETAIL must not be the generic VoiceRuntime fallback string"
    assert "faster-whisper" in detail or "STT" in detail, "DETAIL should name the actual missing capability"


if __name__ == "__main__":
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
