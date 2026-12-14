from __future__ import annotations

from abc import ABC, abstractmethod

from ...models.perception_signal import PerceptionSignal
from ...models.perception_event import SenseType
from ..base_module import SensoryModule

# ~50Hz audio polling. Audio backends typically deliver 20ms chunks.
_POLL_INTERVAL = 0.02


class AuditoryModule(SensoryModule):
    """
    Perceives auditory stimuli: microphone chunks, audio stream input.

    Each emitted signal carries one audio chunk: a time-bounded window
    of raw audio data. The Brain assigns meaning to the audio content.
    This module only concerns itself with continuous acoustic acquisition.
    """

    def __init__(self) -> None:
        super().__init__("auditory", SenseType.AUDITORY)
        self._backend: AudioCaptureBackend | None = None

    def attach_backend(self, backend: AudioCaptureBackend) -> None:
        self._backend = backend

    def _sense_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._running and self._enabled and self._backend is not None:
                chunk = self._backend.read_chunk()
                if chunk is not None:
                    self._emit_signal(PerceptionSignal(
                        raw_data=chunk,
                        source_module=self.module_id,
                        signal_type="audio_chunk",
                    ))
            self._stop_event.wait(_POLL_INTERVAL)


class AudioCaptureBackend(ABC):
    """
    Interface for audio capture backends.

    Implementations might use: PyAudio, sounddevice, platform audio APIs.
    """

    @abstractmethod
    def read_chunk(self) -> dict | None:
        """
        Read one audio chunk from the input stream.

        Returns a dict with at minimum:
            {"sample_rate": int, "channels": int, "duration_ms": int, ...}
        Returns None during silence or when no data is available.
        """
        ...
