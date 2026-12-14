from __future__ import annotations

from abc import ABC, abstractmethod

from ..models.perception_event import PerceptionEvent


class EventBusInterface(ABC):
    """
    Contract the Perception depends on to transmit PerceptionEvents.

    The Event Bus is a completed component and owns all signal transport
    between components. The Perception does not implement transport -
    it only calls this interface.

    A concrete adapter implementing this interface against the real
    Event Bus must be provided by integration code, not here.
    """

    @abstractmethod
    def transmit(self, event: PerceptionEvent) -> None:
        """
        Deliver a PerceptionEvent into the Event Bus for routing
        toward the Brain.

        Must not block sensory acquisition. Implementations should be
        non-blocking or internally queued.
        """
        ...
