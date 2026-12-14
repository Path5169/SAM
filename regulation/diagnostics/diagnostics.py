"""Read-only reporting surface for understanding and debugging regulation.
Diagnostics observes other components; it never mutates state."""
from dataclasses import dataclass
from ..signals.registry import SignalRegistry
from ..modes.mode_manager import ModeManager, ModeTransition
from ..triggers.trigger_framework import TriggerFramework, TriggerEvent
from ..equilibrium.equilibrium_manager import EquilibriumManager, EquilibriumRecord
from ..influence.influence_engine import InfluenceSnapshot


@dataclass(frozen=True)
class DiagnosticsReport:
    tick: int
    signal_levels: dict[str, float]
    mode: str
    mode_transitions_recent: list[ModeTransition]
    trigger_trace_recent: list[TriggerEvent]
    equilibrium_records_recent: list[EquilibriumRecord]
    influence: InfluenceSnapshot


class Diagnostics:
    def __init__(self, registry: SignalRegistry, modes: ModeManager,
                 triggers: TriggerFramework, equilibrium: EquilibriumManager):
        self._registry = registry
        self._modes = modes
        self._triggers = triggers
        self._equilibrium = equilibrium

    def report(self, influence: InfluenceSnapshot, recent: int = 10) -> DiagnosticsReport:
        return DiagnosticsReport(
            tick=self._registry.current_tick,
            signal_levels={h.value: lvl for h, lvl in self._registry.snapshot().items()},
            mode=self._modes.current_mode.value,
            mode_transitions_recent=self._modes.history()[-recent:],
            trigger_trace_recent=self._triggers.trace()[-recent:],
            equilibrium_records_recent=self._equilibrium.records()[-recent:],
            influence=influence,
        )
