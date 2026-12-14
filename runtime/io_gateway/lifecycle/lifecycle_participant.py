"""
LifecycleParticipant: the contract the IOGateway exposes to the HealthSupervisor.

The HealthSupervisor governs application lifecycle.
The IOGateway participates by implementing this interface,
adjusting intake/output flow behaviour at each lifecycle phase.

The HealthSupervisor governs existence. The IOGateway processes within it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum, auto


class LifecyclePhase(Enum):
    """
    Application lifecycle phases as defined by the HealthSupervisor.
    The IOGateway adapts exchange intensity at each phase boundary.
    """

    INITIALIZING = auto()   # Bootstrapping: connect channels, register providers
    ACTIVE = auto()         # Normal operation: full exchange rate
    SUSPENDED = auto()      # Resting: maintain-only exchanges, reduced rate
    RESUMING = auto()       # Waking from suspension: restore exchange capacity
    SHUTDOWN = auto()       # Termination: drain queues, close channels gracefully


class LifecycleParticipant(ABC):
    """
    Abstract base that the IOGatewayCore implements.

    The HealthSupervisor calls these methods at lifecycle transitions.
    Each method must complete promptly: the application cannot wait indefinitely
    for one component to process its last.
    """

    @abstractmethod
    async def on_initialize(self) -> None:
        """
        Phase: INITIALIZING
        Connect intake providers and output channels.
        Register domains in the Exchange Registry.
        Prepare all internal structures but do not begin active exchange.
        """
        ...

    @abstractmethod
    async def on_activate(self) -> None:
        """
        Phase: ACTIVE
        Begin full exchange operations.
        Start the intake and output loops.
        """
        ...

    @abstractmethod
    async def on_suspend(self) -> None:
        """
        Phase: SUSPENDED
        Pause non-essential intake streams.
        Drain the output queue gracefully.
        Maintain connection heartbeats to preserve channels.
        """
        ...

    @abstractmethod
    async def on_resume(self) -> None:
        """
        Phase: RESUMING
        Restore intake streams.
        Resume normal exchange rate.
        """
        ...

    @abstractmethod
    async def on_shutdown(self) -> None:
        """
        Phase: SHUTDOWN
        Drain all pending exchanges (bounded wait).
        Disconnect all channels.
        Flush diagnostics.
        """
        ...

    @abstractmethod
    def current_phase(self) -> LifecyclePhase: ...
