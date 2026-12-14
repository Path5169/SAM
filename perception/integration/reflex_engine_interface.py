from __future__ import annotations

from abc import ABC, abstractmethod

from ..models.perception_event import PerceptionEvent


class ReflexEngineInterface(ABC):
    """
    Contract the Perception depends on to support reflex pathways.

    The Perception detects conditions that may warrant a reflex.
    It does not decide what the reflex is, and it does not execute one.
    The Reflex Engine owns reflex logic and execution entirely.

    A concrete adapter implementing this interface against the real
    Reflex Engine must be provided by integration code, not here.
    """

    @abstractmethod
    def trigger_reflex(self, event: PerceptionEvent) -> None:
        """
        Notify the Reflex Engine of a high-priority PerceptionEvent that
        may require an immediate reflex response.

        This call is advisory: the Perception forwards the signal,
        the Reflex Engine decides whether and how to react.
        Must not block sensory acquisition.
        """
        ...
