from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from threading import Event, Thread
from typing import Callable

from ..models.perception_signal import PerceptionSignal
from ..models.module_state import ModuleState, ModuleStatus
from ..models.perception_event import SenseType

logger = logging.getLogger(__name__)


class SensoryModule(ABC):
    """
    Abstract base for all sensory modules.

    Each module runs a continuous sensing loop in a daemon thread.
    Subclasses implement `_sense_loop`, which should:
    - Respect `self._stop_event` to detect shutdown.
    - Check `self._running` before emitting to respect pause/resume.
    - Call `self._emit_signal()` when a stimulus is detected.

    The module never knows about the pipeline it feeds into. It only
    receives an emitter callback and calls it.
    """

    def __init__(self, module_id: str, sense_type: SenseType) -> None:
        self.module_id = module_id
        self.sense_type = sense_type
        self._enabled: bool = True
        self._running: bool = False
        self._stop_event: Event = Event()
        self._thread: Thread | None = None
        self._emitter: Callable[[PerceptionSignal], None] | None = None
        self._signals_emitted: int = 0
        self._last_signal_at: float | None = None

    
    # Wiring
    

    def set_signal_emitter(self, emitter: Callable[[PerceptionSignal], None]) -> None:
        """Wire this module into the processing pipeline."""
        self._emitter = emitter

    
    # Lifecycle
    

    def start(self) -> None:
        """Launch the sensing thread."""
        if self._running:
            return
        self._stop_event.clear()
        self._running = True
        self._thread = Thread(
            target=self._run,
            daemon=True,
            name=f"sense:{self.module_id}",
        )
        self._thread.start()
        logger.debug("Module started: %s", self.module_id)

    def stop(self) -> None:
        """Permanently stop the sensing thread."""
        self._running = False
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.debug("Module stopped: %s", self.module_id)

    def pause(self) -> None:
        """
        Suspend signal emission without killing the thread.
        Used during application suspension. Thread stays alive.
        """
        self._running = False

    def resume(self) -> None:
        """Resume signal emission after pause."""
        self._running = True

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    
    # Observability
    

    def get_state(self) -> ModuleState:
        if self._stop_event.is_set():
            status = ModuleStatus.INACTIVE
        elif not self._enabled:
            status = ModuleStatus.INACTIVE
        elif self._running:
            status = ModuleStatus.ACTIVE
        else:
            status = ModuleStatus.SUSPENDED
        return ModuleState(
            module_id=self.module_id,
            status=status,
            signals_emitted=self._signals_emitted,
            last_signal_at=self._last_signal_at,
        )

    
    # Internal
    

    def _emit_signal(self, signal: PerceptionSignal) -> None:
        self._last_signal_at = time.monotonic()
        self._signals_emitted += 1
        if self._emitter is not None:
            self._emitter(signal)

    def _run(self) -> None:
        try:
            self._sense_loop()
        except Exception as exc:
            logger.error("Module %s crashed: %s", self.module_id, exc, exc_info=True)

    @abstractmethod
    def _sense_loop(self) -> None:
        """
        Continuously sense the environment until `self._stop_event` is set.
        Only emit when `self._running` is True.
        Use `self._stop_event.wait(interval)` to yield between polls.
        """
        ...
