"""runtime.cli.voice_test: `python sam.py --voice-test`.

The full conversational voice loop -- microphone -> wake word -> STT
-> Brain -> TTS -- driven entirely from the terminal, no browser, no
WebSocket server. Implements none of that pipeline itself: it boots
the application with a real runtime.voice.engines.LocalSpeechEngine and
drives it with the exact same
runtime.voice.server_listener.ServerMicrophoneListener the existing
desktop-deployment path already uses (see scripts/run_runtime.py's
own --server-mic-mode flag and that module's docstring). What this
file adds is terminal framing only: a startup banner that reports
which STT/TTS/wake-word backends actually loaded, the verbose tagged
event log, and turning a missing microphone or missing optional
dependency into a clear message instead of a raw traceback.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from ..models.voice import VoiceMode
from ..orchestrator.bootstrap import start_runtime, stop_runtime
from .event_logger import VerboseEventLogger


async def run_voice_test(
    *,
    application_root: Path | str | None = None,
    wake_word: str = "hey sam",
    mode: str = "wake_word",
    verbose: bool = True,
) -> None:
    # Deferred import: runtime.voice.engines.LocalSpeechEngine itself
    # never eagerly imports faster-whisper/edge-tts/sounddevice (see
    # that module's own docstring) -- importing it here, at the top of
    # this function rather than this module, keeps `import runtime.cli`
    # (done by sam.py for every mode) free of any optional voice
    # dependency too.
    from ..voice.engines import LocalSpeechEngine
    from ..voice.server_audio import MicrophoneNotAvailableError
    from ..voice.server_listener import ServerMicrophoneListener

    print("Booting SAM (voice-test mode: microphone + STT + Brain + TTS -- UI and the WebSocket server are bypassed)...")

    engine = LocalSpeechEngine()
    if not engine.is_available():
        print(
            "WARNING: LocalSpeechEngine reports no working STT or TTS backend "
            "(faster-whisper / edge-tts / pyttsx3 not installed, or import failed). "
            "Continuing -- transcribe()/synthesize() will report 'unavailable' "
            "rather than crash, but voice-test will not produce usable transcripts "
            "or speech until at least one dependency is installed. "
            "See requirements.txt's 'Voice System' section."
        )
    wakeword_note = (
        " (RMS energy fallback -- detects speech-level energy, not the specific "
        "wake-word phrase; install pvporcupine or openwakeword for real keyword "
        "spotting)" if engine.wakeword_backend_name == "rms_energy_fallback" else ""
    )
    print(f"Wake-word backend: {engine.wakeword_backend_name}{wakeword_note}")

    context = await start_runtime(application_root=application_root, speech_engine=engine, wake_word=wake_word)
    print(f"Application composed: {len(context.application.adapters)} components online.")

    event_logger = VerboseEventLogger() if verbose else None
    if event_logger is not None:
        event_logger.attach(context.router)

    voice_mode = VoiceMode.WAKE_WORD if mode == "wake_word" else VoiceMode.CONTINUOUS
    listener = ServerMicrophoneListener(context, wake_word=wake_word)

    try:
        session_id = await listener.start(mode=voice_mode)
    except MicrophoneNotAvailableError as exc:
        print(f"\nERROR: microphone not available: {exc}")
        print(
            "voice-test requires a real input device plus the sounddevice package "
            "(pip install sounddevice; on Debian/Ubuntu also `apt install "
            "libportaudio2`). The browser-mic voice path (python sam.py --web) is "
            "unaffected by this -- only this terminal-microphone mode needs it."
        )
        if event_logger is not None:
            event_logger.detach(context.router)
        await stop_runtime(context)
        return

    print(f"\nMicrophone open -- session={session_id}, mode={voice_mode.value}.")
    if voice_mode is VoiceMode.WAKE_WORD:
        print(f'Say "{wake_word}" and then speak. Ctrl-C to stop.\n')
    else:
        print("Continuous mode: speak any time. Ctrl-C to stop.\n")

    try:
        await asyncio.Future()  # runs until Ctrl-C / cancellation
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    finally:
        print("\nStopping voice test...")
        await listener.stop()
        if event_logger is not None:
            event_logger.detach(context.router)
        await stop_runtime(context)
        print("Done.")
