from __future__ import annotations

from abc import ABC, abstractmethod


class ComponentRegistryAttachable(ABC):
    """
    Contract the ComponentRegistry depends on to attach an component into the application.

    The ComponentRegistry owns structural composition: which components exist, how
    they're wired together, and the rules governing attachment order
    and dependency resolution. The Perception does not attach
    itself: it exposes this contract so the ComponentRegistry can attach it.

    PerceptionCore implements this interface. The ComponentRegistry is responsible
    for instantiating PerceptionCore with its required dependencies
    (EventBusInterface, ReflexEngineInterface adapters) and calling
    `attach()` during application assembly.
    """

    @abstractmethod
    def component_id(self) -> str:
        """Unique identifier for this component, used by the ComponentRegistry's registry."""
        ...

    @abstractmethod
    def attach(self) -> None:
        """
        Called by the ComponentRegistry once all declared dependencies are
        resolved and wired. Must not perform sensing: only structural
        readiness. Actual perception begins at `initialize()`
        (see HealthSupervisorManagedComponent), which the HealthSupervisor calls afterward.
        """
        ...
