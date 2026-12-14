from __future__ import annotations

from abc import ABC, abstractmethod

from ...models.perception_signal import PerceptionSignal
from ...models.perception_event import SenseType
from ..base_module import SensoryModule

_POLL_INTERVAL = 0.1


class SystemAwarenessModule(SensoryModule):
    """
    Perceives OS-level environment changes:
    - Active application / window focus changes
    - File system events
    - Clipboard changes
    - Device state changes (battery, connectivity, etc.)

    OS backends deliver events in batches per poll. Each event in the batch
    is emitted as a separate PerceptionSignal, preserving individual resolution.
    """

    def __init__(self) -> None:
        super().__init__("system_awareness", SenseType.SYSTEM_AWARENESS)
        self._backend: OSEventBackend | None = None

    def attach_backend(self, backend: OSEventBackend) -> None:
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


class OSEventBackend(ABC):
    """
    Interface for OS-level event sources.

    Implementations might use: watchdog (file system), pygetwindow,
    platform-native APIs (win32, AppKit, X11), etc.
    """

    @abstractmethod
    def poll_events(self) -> list[dict]:
        """
        Return all OS events that occurred since the last poll.

        Each event dict must contain:
            {"type": str, "data": dict}

        Valid event types include (non-exhaustive):
            "window_focus", "clipboard_change", "file_created",
            "file_modified", "device_connected", "critical_error"
        """
        ...
