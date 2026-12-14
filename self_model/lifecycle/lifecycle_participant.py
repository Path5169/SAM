"""Lifecycle participation contract.

The HealthSupervisor governs the application's lifecycle and decides WHEN transitions
happen. The Self Model never initiates a transition; it only reacts so its
internal representation of "what state am I in" stays truthful.
"""

from abc import ABC, abstractmethod


class LifecycleParticipant(ABC):
    @abstractmethod
    def on_initialize(self) -> None:
        """Called once, before the application becomes active."""

    @abstractmethod
    def on_activate(self) -> None:
        """Called when the HealthSupervisor brings the application to a running state."""

    @abstractmethod
    def on_suspend(self, reason: str | None = None) -> None:
        """Called when the HealthSupervisor pauses the application (e.g. entering sleep)."""

    @abstractmethod
    def on_resume(self) -> None:
        """Called when the HealthSupervisor resumes a suspended application."""

    @abstractmethod
    def on_shutdown(self, reason: str | None = None) -> None:
        """Called when the HealthSupervisor terminates the application."""
