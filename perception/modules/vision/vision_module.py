from __future__ import annotations

from abc import ABC, abstractmethod

from ...models.perception_signal import PerceptionSignal
from ...models.perception_event import SenseType
from ..base_module import SensoryModule

# ~30fps polling ceiling. ChangeDetector handles identical frame suppression.
_POLL_INTERVAL = 0.033


class VisionModule(SensoryModule):
    """
    Perceives visual stimuli: screen frames, camera input, image streams.

    A ScreenCaptureBackend must be attached before this module is useful.
    Without a backend it runs silently, ready to perceive when one is attached.

    Actual capture implementations (screenshot libs, OpenCV, etc.) live in
    backends: not here. This module only concerns itself with the act of
    continuous visual acquisition.
    """

    def __init__(self) -> None:
        super().__init__("vision", SenseType.VISION)
        self._backend: ScreenCaptureBackend | None = None

    def attach_backend(self, backend: ScreenCaptureBackend) -> None:
        self._backend = backend

    def _sense_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._running and self._enabled and self._backend is not None:
                frame = self._backend.capture()
                if frame is not None:
                    self._emit_signal(PerceptionSignal(
                        raw_data=frame,
                        source_module=self.module_id,
                        signal_type="screen_frame",
                    ))
            self._stop_event.wait(_POLL_INTERVAL)


class ScreenCaptureBackend(ABC):
    """
    Interface for visual capture backends.

    Implementations might use: PIL/Pillow, mss, OpenCV, platform APIs.
    This interface is the only contract the VisionModule depends on.
    """

    @abstractmethod
    def capture(self) -> dict | None:
        """
        Capture a single frame.

        Returns a dict with at minimum: {"width": int, "height": int, ...}.
        Returns None if no new frame is available (e.g. during idle capture).
        """
        ...
