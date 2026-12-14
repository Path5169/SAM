"""Central coordinator of the Regulation module.

RegulationCore aggregates regulation and distributes modulation signals.
It coordinates; it does not govern. It never asks "what should SAM do" -
only "how should the application be tuned right now."
"""
from ..signals.registry import SignalRegistry
from ..signals.signal import SignalType
from ..modes.mode_manager import ModeManager
from ..influence.influence_engine import InfluenceEngine, InfluenceSnapshot
from ..equilibrium.equilibrium_manager import EquilibriumManager
from ..triggers.trigger_framework import TriggerFramework, TriggerEvent
from ..adaptation.adaptation_layer import AdaptationLayer
from ..diagnostics.diagnostics import Diagnostics, DiagnosticsReport
from ..lifecycle.lifecycle import LifecycleParticipant, LifecycleState
from ..interfaces.component_contracts import ModulationBus


class RegulationCore:
    def __init__(self, modulation_bus: ModulationBus | None = None,
                 signal_baselines: dict[SignalType, float] | None = None):
        self._registry = SignalRegistry(baselines=signal_baselines)
        self._modes = ModeManager()
        self._influence_engine = InfluenceEngine()
        self._equilibrium = EquilibriumManager()
        self._adaptation = AdaptationLayer()
        self._triggers = TriggerFramework(sensitivity_provider=self._adaptation.sensitivity_for)
        self._diagnostics = Diagnostics(self._registry, self._modes, self._triggers, self._equilibrium)
        self._lifecycle = LifecycleParticipant()
        self._modulation_bus = modulation_bus
        self._latest_influence: InfluenceSnapshot | None = None

    # Lifecycle participation (HealthSupervisor-governed)
    def initialize(self) -> None:
        self._lifecycle.initialize()

    def activate(self) -> None:
        self._lifecycle.activate()

    def suspend(self) -> None:
        self._lifecycle.suspend()

    def resume(self) -> None:
        self._lifecycle.resume()

    def shutdown(self) -> None:
        self._lifecycle.shutdown()

    @property
    def lifecycle_state(self) -> LifecycleState:
        return self._lifecycle.state

    # Trigger intake (Threat Monitor, HealthSupervisor, Brain, Diagnostics)
    def submit_trigger(self, event: TriggerEvent) -> None:
        if self._lifecycle.state != LifecycleState.ACTIVE:
            return  # regulation only occurs while the application is active
        self._adaptation.record_occurrence(event.source, event.kind)
        self._triggers.process(event, self._registry)

    # Core regulation cycle: one call per application tick
    def tick(self) -> InfluenceSnapshot:
        self._registry.tick()
        self._adaptation.tick()
        self._equilibrium.regulate(self._registry)

        snapshot = self._registry.snapshot()
        mode = self._modes.evaluate(snapshot, self._registry.current_tick)
        influence = self._influence_engine.compute(snapshot, mode)
        self._latest_influence = influence

        if self._modulation_bus is not None:
            self._modulation_bus.publish_influence(influence)

        return influence

    # Read access for other components and diagnostics
    def current_influence(self) -> InfluenceSnapshot | None:
        return self._latest_influence

    def diagnostics_report(self) -> DiagnosticsReport:
        influence = self._latest_influence or self._influence_engine.compute(
            self._registry.snapshot(), self._modes.current_mode
        )
        return self._diagnostics.report(influence)
