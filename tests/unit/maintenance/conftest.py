"""Shared test fakes that satisfy the integration Protocols. These stand
in for adapters that would otherwise live with each real component.
"""

from __future__ import annotations

from datetime import datetime, timezone

try:
    import pytest
    _PYTEST = True
except ImportError:
    # pytest is an optional test runner: all test functions in this component
    # are plain def test_*() and import from this file directly, so it
    # runs fine without pytest (e.g. `python3 tests/test_core.py`).
    _PYTEST = False

from maintenance.types import (
    ReclamationCandidate,
    WasteCandidate,
    WasteCategory,
    WastePriority,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class FakeWasteSource:
    def __init__(self, component: str, candidates: list[WasteCandidate] | None = None):
        self._component = component
        self._candidates = candidates or []
        self.removed: list[str] = []

    def component_name(self) -> str:
        return self._component

    def scan_for_waste(self):
        return list(self._candidates)

    def remove_waste(self, candidate_id: str) -> bool:
        self.removed.append(candidate_id)
        self._candidates = [c for c in self._candidates if c.candidate_id != candidate_id]
        return True


class FailingWasteSource:
    def component_name(self) -> str:
        return "broken_component"

    def scan_for_waste(self):
        raise RuntimeError("simulated component failure")


class FakeArchivableSource:
    def __init__(self, component: str):
        self._component = component
        self.confirmed: list[str] = []

    def component_name(self) -> str:
        return self._component

    def export_for_archive(self, candidate_id: str) -> bytes:
        return f"payload-for-{candidate_id}".encode()

    def confirm_archived(self, candidate_id: str) -> None:
        self.confirmed.append(candidate_id)


class FakeResourceOwner:
    def __init__(self, name: str, candidates: list[ReclamationCandidate] | None = None):
        self._name = name
        self._candidates = candidates or []
        self.released: list[str] = []

    def owner_name(self) -> str:
        return self._name

    def list_idle_resources(self):
        return list(self._candidates)

    def release_resource(self, resource_id: str) -> bool:
        self.released.append(resource_id)
        return True


class FakeSignalEmitter:
    def __init__(self):
        self.signals = []

    def emit(self, signal) -> None:
        self.signals.append(signal)


class FakeSleepWindowProvider:
    def __init__(self, open_: bool = False):
        self.open_ = open_

    def is_cleanup_window_open(self) -> bool:
        return self.open_


class FakePainSignalSource:
    def __init__(self, ids: list[str] | None = None):
        self.ids = ids or []

    def persistent_pain_signal_ids(self):
        return list(self.ids)


def make_candidate(
    candidate_id: str = "c1",
    source_component: str = "brain",
    category: WasteCategory = WasteCategory.UNUSED_STATE,
    confidence: float = 0.9,
    priority: WastePriority = WastePriority.MEDIUM,
) -> WasteCandidate:
    return WasteCandidate(
        candidate_id=candidate_id,
        source_component=source_component,
        category=category,
        description="test candidate",
        confidence=confidence,
        priority=priority,
    )


if _PYTEST:
    @pytest.fixture
    def candidate_factory():
        return make_candidate
else:
    def candidate_factory():
        return make_candidate
