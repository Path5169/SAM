"""Integration contracts.

These Protocols describe what the Maintenance System expects from other
components. The Maintenance System never implements another component's side of
these contracts -- it only consumes them. Each existing component is expected
to expose a small adapter satisfying the relevant protocol; that adapter
lives with that component, not here.

Future components (Skin, Self Model) are intentionally NOT given adapters
yet. The protocols below are written generically enough that future
components can satisfy them later without any change to the Maintenance
System.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from .events import CleanupSignal
from .types import ReclamationCandidate, WasteCandidate


@runtime_checkable
class WasteSource(Protocol):
    """Implemented by an adapter belonging to another component.

    Examples: Brain (obsolete cognitive artifacts), Reward (stale
    reinforcement records), Ingestion (failed transformation
    artifacts), Resource Bus (stale transport records), Respiratory
    System (expired exchange artifacts), Threat Monitor (resolved threat
    artifacts), Reflex Engine (obsolete reflex histories).
    """

    def component_name(self) -> str: ...

    def scan_for_waste(self) -> Sequence[WasteCandidate]: ...


@runtime_checkable
class RemovableWasteSource(WasteSource, Protocol):
    """A WasteSource that can also perform the actual removal.

    The Maintenance System decides *what* and *when*; the owning component
    performs the *how*, since the Maintenance System does not own the
    underlying resources.
    """

    def remove_waste(self, candidate_id: str) -> bool: ...


@runtime_checkable
class ArchivableSource(Protocol):
    """Implemented by components that hold material worth archiving rather
    than deleting outright (e.g. Reward reinforcement history,
    Incident Signals resolved pain histories, performance/maintenance logs).
    """

    def component_name(self) -> str: ...

    def export_for_archive(self, candidate_id: str) -> bytes: ...

    def confirm_archived(self, candidate_id: str) -> None: ...


@runtime_checkable
class ResourceOwner(Protocol):
    """Implemented by components that hold reclaimable resources: caches,
    handles, allocations, idle structures.
    """

    def owner_name(self) -> str: ...

    def list_idle_resources(self) -> Sequence[ReclamationCandidate]: ...

    def release_resource(self, resource_id: str) -> bool: ...


@runtime_checkable
class SignalEmitter(Protocol):
    """The Event Bus's inbound signal surface. The Maintenance System
    announces cleanup events; it never becomes a communication system in
    its own right.
    """

    def emit(self, signal: CleanupSignal) -> None: ...


@runtime_checkable
class ArchiveStorageBackend(Protocol):
    """Where archived payloads actually live. The Maintenance System
    coordinates archiving but is not long-term memory -- the durable
    store is someone else's responsibility (e.g. a future Skin/storage
    component, or infrastructure outside the component model entirely).
    """

    def store(self, key: str, payload: bytes) -> str: ...

    def retrieve(self, key: str) -> bytes: ...

    def exists(self, key: str) -> bool: ...


@runtime_checkable
class SleepWindowProvider(Protocol):
    """The Idle Cycle tells the Maintenance System when a recovery
    period -- and therefore a deep-cleanup window -- is open. Sleep
    coordinates restoration; the Maintenance System only performs
    sanitation inside the window it is given.
    """

    def is_cleanup_window_open(self) -> bool: ...


@runtime_checkable
class PainSignalSource(Protocol):
    """The Incident Signals exposes persistent pain signals. The Maintenance
    System treats long-lived pain as a hint that something needs cleanup
    attention -- it does not manage or interpret pain itself.
    """

    def persistent_pain_signal_ids(self) -> Sequence[str]: ...


@runtime_checkable
class LifecycleParticipant(Protocol):
    """Implemented by the Maintenance System itself so the HealthSupervisor can drive
    its lifecycle. The HealthSupervisor governs lifecycle; the Maintenance System only
    participates.
    """

    def on_initialize(self) -> None: ...
    def on_activate(self) -> None: ...
    def on_suspend(self) -> None: ...
    def on_resume(self) -> None: ...
    def on_shutdown(self) -> None: ...
