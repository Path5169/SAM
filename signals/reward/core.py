"""Reward Core: the coordinating facade of the Reward.

Wires the Generator, Reinforcement Tracker, Decay Engine, and Repository
together; owns the system's lifecycle state; and is the single public
entry point other components are expected to call through. RewardCore itself
contains no scoring or decay math: it delegates to the components it
coordinates, which is what keeps it from becoming a god object.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum, auto
from typing import Iterable

from .decay import RewardDecayEngine
from .generator import RewardGenerator
from .interfaces import RewardAwarenessSink, SignalPropagator
from .persistence import RewardRepository
from .reinforcement import ReinforcementEntry, ReinforcementTracker
from .types import OutcomeReport, RewardAwarenessNotification, RewardSignal


class LifecycleState(Enum):
    DORMANT = auto()
    INITIALIZED = auto()
    ACTIVE = auto()
    SUSPENDED = auto()
    SHUTDOWN = auto()


class RewardCore:
    def __init__(
        self,
        generator: RewardGenerator,
        tracker: ReinforcementTracker,
        decay_engine: RewardDecayEngine,
        repository: RewardRepository,
        *,
        awareness_sinks: Iterable[RewardAwarenessSink] = (),
        propagators: Iterable[SignalPropagator] = (),
    ) -> None:
        self._generator = generator
        self._tracker = tracker
        self._decay_engine = decay_engine
        self._repository = repository
        self._awareness_sinks = list(awareness_sinks)
        self._propagators = list(propagators)
        self._state = LifecycleState.DORMANT

    @property
    def state(self) -> LifecycleState:
        return self._state

    def add_awareness_sink(self, sink: RewardAwarenessSink) -> None:
        """Register an awareness sink if not already attached."""
        if sink not in self._awareness_sinks:
            self._awareness_sinks.append(sink)

    def add_propagator(self, propagator: SignalPropagator) -> None:
        """Register a signal propagator if not already attached."""
        if propagator not in self._propagators:
            self._propagators.append(propagator)

    # -- lifecycle (see lifecycle.py for the HealthSupervisor-facing adapter) -----

    def initialize(self) -> None:
        self._tracker.restore(self._repository.load_entries())
        self._state = LifecycleState.INITIALIZED

    def activate(self) -> None:
        if self._state not in (LifecycleState.INITIALIZED, LifecycleState.SUSPENDED):
            raise RuntimeError(f"cannot activate from state {self._state}")
        self._state = LifecycleState.ACTIVE

    def suspend(self) -> None:
        if self._state is not LifecycleState.ACTIVE:
            raise RuntimeError(f"cannot suspend from state {self._state}")
        self._flush()
        self._state = LifecycleState.SUSPENDED

    def resume(self) -> None:
        if self._state is not LifecycleState.SUSPENDED:
            raise RuntimeError(f"cannot resume from state {self._state}")
        self._state = LifecycleState.ACTIVE

    def shutdown(self) -> None:
        self._flush()
        self._state = LifecycleState.SHUTDOWN

    # -- core behavior ---------------------------------------------------

    def process_outcome(self, report: OutcomeReport) -> RewardSignal | None:
        """The single entry point other components call to report an outcome.

        Silently ignored (returns None) unless the system is ACTIVE: this
        is the system's defined behavior for initialization/suspension/
        shutdown windows, rather than raising on every caller.
        """
        if self._state is not LifecycleState.ACTIVE:
            return None

        signal = self._generator.generate(report)
        if signal is None:
            return None

        self._tracker.reinforce(signal)
        self._repository.save_signal(signal)
        self._notify(signal)
        return signal

    def active_patterns(self, n: int = 10) -> list[tuple[str, float]]:
        return self._tracker.top_patterns(n)

    def reinforcement_for(self, pattern_key: str) -> ReinforcementEntry | None:
        return self._tracker.entry(pattern_key)

    def projected_strength(self, pattern_key: str, *, at: datetime) -> float:
        """Read-only projection of a pattern's strength at a future or past moment."""
        return self._tracker.current_strength(pattern_key, at=at)

    def _notify(self, signal: RewardSignal) -> None:
        strength = self._tracker.current_strength(signal.pattern_key, at=signal.created_at)
        notification = RewardAwarenessNotification.from_signal(signal, strength)
        for sink in self._awareness_sinks:
            sink.on_reward_awareness(notification)
        for propagator in self._propagators:
            propagator.propagate(signal)

    def _flush(self) -> None:
        self._repository.save_entries(list(self._tracker.all_entries().values()))
