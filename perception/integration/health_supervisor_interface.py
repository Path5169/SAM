from __future__ import annotations

from abc import ABC, abstractmethod


class HealthSupervisorManagedComponent(ABC):
    """
    Contract the HealthSupervisor depends on to govern this component's lifecycle.

    The HealthSupervisor owns application-wide lifecycle state and decides when each
    component initializes, suspends, resumes, or shuts down. The Sensory
    System does not decide its own lifecycle: it implements this
    contract so the HealthSupervisor can drive it.

    PerceptionCore implements this interface. The HealthSupervisor holds a reference
    to it and calls these methods at the appropriate moments.
    """

    @abstractmethod
    def initialize(self) -> None:
        """Called once by the HealthSupervisor during application startup."""
        ...

    @abstractmethod
    def suspend(self) -> None:
        """Called by the HealthSupervisor when the application enters a suspended state."""
        ...

    @abstractmethod
    def resume(self) -> None:
        """Called by the HealthSupervisor when the application resumes from suspension."""
        ...

    @abstractmethod
    def shutdown(self) -> None:
        """Called by the HealthSupervisor during application termination."""
        ...
