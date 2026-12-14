from __future__ import annotations

import logging

from .perception_registry import PerceptionRegistry
from .lifecycle import SensoryLifecycle, ApplicationState
from ..models.perception_signal import PerceptionSignal
from ..processing.normalizer import Normalizer
from ..processing.change_detector import ChangeDetector
from ..processing.noise_reducer import NoiseReducer
from ..integration.event_bus_interface import EventBusInterface
from ..integration.reflex_engine_interface import ReflexEngineInterface
from ..integration.health_supervisor_interface import HealthSupervisorManagedComponent
from ..integration.component_registry_interface import ComponentRegistryAttachable
from ..diagnostics.perception_diagnostics import SensoryDiagnostics
from ..modules.base_module import SensoryModule

logger = logging.getLogger(__name__)


class PerceptionCore(HealthSupervisorManagedComponent, ComponentRegistryAttachable):
    """
    The central coordinator of perception.

    Responsibilities:
    - Initialize and manage sensory modules.
    - Own the signal processing pipeline.
    - Route PerceptionEvents to the Event Bus and Reflex Engine.
    - Participate in the application lifecycle.

    PerceptionCore does not interpret signals. It transforms and routes them.
    """

    def __init__(
        self,
        event_bus: EventBusInterface,
        reflex_engine: ReflexEngineInterface,
    ) -> None:
        self._registry = PerceptionRegistry()
        self._lifecycle = SensoryLifecycle()
        self._normalizer = Normalizer()
        self._change_detector = ChangeDetector()
        self._noise_reducer = NoiseReducer()
        self._diagnostics = SensoryDiagnostics()
        self._event_bus = event_bus
        self._reflex_engine = reflex_engine

        self._lifecycle.register_listener(self._on_lifecycle_change)

    
    # ComponentRegistryAttachable
    

    def component_id(self) -> str:
        return "perception"

    def attach(self) -> None:
        """
        Structural readiness hook called by the ComponentRegistry.
        No sensing occurs here: only confirmation that dependencies
        (EventBusInterface, ReflexEngineInterface) are wired.
        """
        logger.info("Perception: attached to application component_registry")

    
    # HealthSupervisorManagedComponent (Lifecycle)
    

    def initialize(self) -> None:
        """Boot the Perception. Called once by the HealthSupervisor at application startup."""
        self._lifecycle.transition(ApplicationState.INITIALIZING)
        logger.info("Perception: initializing")
        self._lifecycle.transition(ApplicationState.ACTIVE)
        self._start_all_enabled_modules()
        logger.info("Perception: active")

    def suspend(self) -> None:
        """Pause all perception. Called by the HealthSupervisor during application suspension."""
        self._lifecycle.transition(ApplicationState.SUSPENDED)
        self._pause_all_modules()
        logger.info("Perception: suspended")

    def resume(self) -> None:
        """Resume perception after suspension."""
        self._lifecycle.transition(ApplicationState.ACTIVE)
        self._resume_all_modules()
        logger.info("Perception: resumed")

    def shutdown(self) -> None:
        """Terminate all perception. Called by the HealthSupervisor at application shutdown."""
        self._lifecycle.transition(ApplicationState.SHUTTING_DOWN)
        self._stop_all_modules()
        self._lifecycle.transition(ApplicationState.TERMINATED)
        logger.info("Perception: terminated")

    
    # Module management
    

    def attach_module(self, module: SensoryModule) -> None:
        """
        Register a sensory module and wire it into the pipeline.
        If the system is already active, the module starts immediately.
        """
        module.set_signal_emitter(self._receive_signal)
        self._registry.register(module)
        if self._lifecycle.is_perceiving() and module.is_enabled:
            module.start()
        logger.info("Module attached: %s", module.module_id)

    def detach_module(self, module_id: str) -> None:
        """Stop and remove a sensory module."""
        module = self._registry.get(module_id)
        module.stop()
        self._registry.deregister(module_id)
        logger.info("Module detached: %s", module_id)

    
    # Public surfaces
    

    @property
    def registry(self) -> PerceptionRegistry:
        return self._registry

    @property
    def lifecycle(self) -> SensoryLifecycle:
        return self._lifecycle

    @property
    def diagnostics(self) -> SensoryDiagnostics:
        return self._diagnostics

    
    # Signal processing pipeline
    

    def _receive_signal(self, signal: PerceptionSignal) -> None:
        """
        Entry point for all raw signals from sensory modules.

        Pipeline:
            PerceptionSignal
                → NoiseReducer  (suppress debounced / high-frequency duplicates)
                → ChangeDetector (suppress semantically identical repeated signals)
                → Normalizer    (produce PerceptionEvent)
                → ReflexEngine    (if reflex candidate)
                → EventBus (always, for Brain delivery)
        """
        if not self._lifecycle.is_perceiving():
            return

        self._diagnostics.record_signal_received(signal)

        if self._noise_reducer.should_suppress(signal):
            self._diagnostics.record_noise_suppressed(signal)
            return

        if not self._change_detector.is_change(signal):
            self._diagnostics.record_change_suppressed(signal)
            return

        event = self._normalizer.normalize(signal)
        self._diagnostics.record_event_generated(event)

        if event.is_reflex_candidate:
            self._reflex_engine.trigger_reflex(event)
            self._diagnostics.record_reflex_triggered(event)

        self._event_bus.transmit(event)

    
    # Internal helpers
    

    def _on_lifecycle_change(
        self, previous: ApplicationState, current: ApplicationState
    ) -> None:
        logger.debug("Lifecycle transition: %s → %s", previous.value, current.value)

    def _start_all_enabled_modules(self) -> None:
        for module in self._registry.all_enabled():
            module.start()

    def _pause_all_modules(self) -> None:
        for module in self._registry.all_modules():
            module.pause()

    def _resume_all_modules(self) -> None:
        for module in self._registry.all_enabled():
            module.resume()

    def _stop_all_modules(self) -> None:
        for module in self._registry.all_modules():
            module.stop()
