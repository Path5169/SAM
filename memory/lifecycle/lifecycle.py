from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Callable


class LifecycleState(Enum):
    UNINITIALIZED = "uninitialized"
    INITIALIZING = "initializing"
    ACTIVE = "active"
    SUSPENDING = "suspending"
    SUSPENDED = "suspended"
    RESUMING = "resuming"
    SHUTTING_DOWN = "shutting_down"
    SHUTDOWN = "shutdown"


_VALID_TRANSITIONS: dict[LifecycleState, set[LifecycleState]] = {
    # Standalone memory stores may be used and closed without the application
    # lifecycle ever calling initialize(). They still need a clean shutdown.
    LifecycleState.UNINITIALIZED: {LifecycleState.INITIALIZING, LifecycleState.SHUTTING_DOWN},
    LifecycleState.INITIALIZING: {LifecycleState.ACTIVE},
    LifecycleState.ACTIVE: {LifecycleState.SUSPENDING, LifecycleState.SHUTTING_DOWN},
    LifecycleState.SUSPENDING: {LifecycleState.SUSPENDED},
    LifecycleState.SUSPENDED: {LifecycleState.RESUMING, LifecycleState.SHUTTING_DOWN},
    LifecycleState.RESUMING: {LifecycleState.ACTIVE},
    LifecycleState.SHUTTING_DOWN: {LifecycleState.SHUTDOWN},
    LifecycleState.SHUTDOWN: set(),
}


class MemoryLifecycle:
    """
    Manages the Memory System's participation in SAM's application lifecycle.

    The HealthSupervisor governs lifecycle transitions.
    The Memory System registers hooks and responds appropriately:

      INITIALIZING  → restore persistent state, warm indexes
      SUSPENDING    → flush working memory, checkpoint recent memories
      RESUMING      → reload state, re-warm indexes
      SHUTTING_DOWN → final consolidation, archive volatile traces

    Hooks are registered per state. Multiple hooks per state are supported
    and run in registration order. Hook exceptions are silenced to prevent
    a failing hook from blocking a lifecycle transition.
    """

    def __init__(self) -> None:
        self._state = LifecycleState.UNINITIALIZED
        self._history: list[tuple[LifecycleState, datetime]] = [
            (LifecycleState.UNINITIALIZED, datetime.now(timezone.utc).replace(tzinfo=None))
        ]
        self._hooks: dict[LifecycleState, list[Callable[[], None]]] = {
            s: [] for s in LifecycleState
        }

    @property
    def state(self) -> LifecycleState:
        return self._state

    def is_active(self) -> bool:
        return self._state == LifecycleState.ACTIVE

    
    # Lifecycle transitions (called by HealthSupervisor / MemoryCore)
    

    def initialize(self) -> None:
        self._transition(LifecycleState.INITIALIZING)
        self._run_hooks(LifecycleState.INITIALIZING)
        self._transition(LifecycleState.ACTIVE)

    def suspend(self) -> None:
        if self._state != LifecycleState.ACTIVE:
            return
        self._transition(LifecycleState.SUSPENDING)
        self._run_hooks(LifecycleState.SUSPENDING)
        self._transition(LifecycleState.SUSPENDED)

    def resume(self) -> None:
        if self._state != LifecycleState.SUSPENDED:
            return
        self._transition(LifecycleState.RESUMING)
        self._run_hooks(LifecycleState.RESUMING)
        self._transition(LifecycleState.ACTIVE)

    def shutdown(self) -> None:
        if self._state == LifecycleState.SHUTDOWN:
            return
        self._transition(LifecycleState.SHUTTING_DOWN)
        self._run_hooks(LifecycleState.SHUTTING_DOWN)
        self._transition(LifecycleState.SHUTDOWN)

    
    # Hook registration
    

    def register_hook(
        self, state: LifecycleState, callback: Callable[[], None]
    ) -> None:
        self._hooks[state].append(callback)

    
    # Inspection
    

    def state_history(self) -> list[tuple[str, str]]:
        return [(s.value, t.isoformat()) for s, t in self._history]

    
    # Internal
    

    def _transition(self, new_state: LifecycleState) -> None:
        allowed = _VALID_TRANSITIONS.get(self._state, set())
        if new_state not in allowed:
            raise RuntimeError(
                f"Invalid lifecycle transition: {self._state.value} → {new_state.value}"
            )
        self._state = new_state
        self._history.append((new_state, datetime.now(timezone.utc).replace(tzinfo=None)))

    def _run_hooks(self, state: LifecycleState) -> None:
        for hook in self._hooks.get(state, []):
            try:
                hook()
            except Exception:
                pass
