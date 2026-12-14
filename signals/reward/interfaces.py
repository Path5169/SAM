"""Integration contracts for the Reward.

These Protocols define how the Reward talks to the rest of the
application. The Reward depends only on these shapes, never on
concrete classes belonging to other components, so other components can change
their internals freely as long as they keep satisfying (or being
satisfied by) these contracts.

Protocols prefixed `Future*` describe integration points for components that
do not exist yet (Idle Cycle, Self Model). They are declared so the
Reward's public surface is forward-compatible, but nothing in
this package implements or calls them.
"""
from __future__ import annotations

from typing import Mapping, Protocol, runtime_checkable

from .reinforcement import ReinforcementEntry
from .types import RewardAwarenessNotification, RewardSignal


@runtime_checkable
class RewardAwarenessSink(Protocol):
    """Implemented by the Brain (or any consumer) to receive reward awareness.

    The Reward calls this after every accepted outcome. It never
    blocks on the result and never receives anything back: awareness is
    one-directional, informational, and non-commanding.
    """
    def on_reward_awareness(self, notification: RewardAwarenessNotification) -> None: ...


@runtime_checkable
class SignalPropagator(Protocol):
    """Implemented by a Event Bus bridge to relay signals to other components."""
    def propagate(self, signal: RewardSignal) -> None: ...


@runtime_checkable
class LifecycleParticipant(Protocol):
    """Implemented by every component the HealthSupervisor manages."""
    def on_initialize(self) -> None: ...
    def on_activate(self) -> None: ...
    def on_suspend(self) -> None: ...
    def on_resume(self) -> None: ...
    def on_shutdown(self) -> None: ...


@runtime_checkable
class FutureSleepConsolidationHook(Protocol):
    """Not implemented. Reserved for the future Idle Cycle.

    Intended use: during sleep, replay and consolidate high-value
    reinforcement entries, and/or accelerate decay of low-value ones.
    """
    def consolidate(self, entries: Mapping[str, ReinforcementEntry]) -> None: ...


@runtime_checkable
class FutureSelfModelRewardQuery(Protocol):
    """Not implemented. Reserved for the future Self Model.

    Intended use: let the Self Model ask "what has helped SAM thrive" for
    use in self-narrative or preference formation, without the Reward
    System needing to know anything about the Self Model.
    """
    def query_top_patterns(self, n: int) -> list[tuple[str, float]]: ...
