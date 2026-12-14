"""runtime.voice.engines: where real SpeechEngine implementations live.

LocalSpeechEngine (local_engine.py) is the real engine: faster-whisper
for transcription, edge-tts (with a pyttsx3 fallback) for synthesis,
and a pluggable wake-word backend (pvporcupine / openwakeword / an
honestly-labeled RMS-energy fallback). NullSpeechEngine
(runtime.contracts.speech) remains the default when no engine is
passed to start_runtime() -- LocalSpeechEngine must be opted into
explicitly, since it has real dependencies (see requirements.txt)
that NullSpeechEngine deliberately has none of.

To wire it in:

    from runtime.voice.engines import LocalSpeechEngine
    context = await start_runtime(speech_engine=LocalSpeechEngine())

No other runtime code changes -- VoiceRuntime and the WebSocket
protocol are both already built against the SpeechEngine Protocol,
not against NullSpeechEngine specifically, so this swap is the only
line that changes (see
runtime/contracts/speech.py for the Protocol; see
docs/architecture/ARCHITECTURE.md for the full wiring guide, including
the optional server-side always-listening mode).

Import of this package itself never requires faster-whisper, edge-tts,
or pyttsx3 to be installed -- LocalSpeechEngine defers those imports
to the methods that need them (see local_engine.py's module
docstring), and degrades each capability independently and honestly
if a dependency is missing.
"""
from __future__ import annotations

from .local_engine import LocalSpeechEngine

__all__: list[str] = ["LocalSpeechEngine"]
