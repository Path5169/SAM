from __future__ import annotations

from abc import ABC, abstractmethod

from ...models.perception_signal import PerceptionSignal
from ...models.perception_event import SenseType
from ..base_module import SensoryModule

# 100Hz polling for responsive input detection.
_POLL_INTERVAL = 0.01


class InputAwarenessModule(SensoryModule):
    """
    Perceives human input events: keyboard presses, mouse movements,
    mouse clicks, scroll events.

    Input events arrive at high frequency. The NoiseReducer upstream
    handles debouncing. This module only concerns itself with acquisition.
    """

    def __init__(self) -> None:
        super().__init__("input_awareness", SenseType.INPUT_AWARENESS)
        self._backend: InputEventBackend | None = None

    def attach_backend(self, backend: InputEventBackend) -> None:
        self._backend = backend

    def _sense_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._running and self._enabled and self._backend is not None:
                for event in self._backend.poll_events():
                    self._emit_signal(PerceptionSignal(
                        raw_data=event.get("data", {}),
                        source_module=self.module_id,
                        signal_type=event["type"],
                    ))
            self._stop_event.wait(_POLL_INTERVAL)


class InputEventBackend(ABC):
    """
    Interface for keyboard and mouse input backends.

    Implementations might use: pynput, keyboard/mouse libs,
    platform-native input APIs (win32, Quartz, X11).
    """

    @abstractmethod
    def poll_events(self) -> list[dict]:
        """
        Return all input events that occurred since the last poll.

        Each event dict must contain:
            {"type": str, "data": dict}

        Valid event types include (non-exhaustive):
            "key_press", "key_release", "mouse_move",
            "mouse_click", "mouse_scroll"
        """
        ...
