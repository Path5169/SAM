import contextlib

try:
    import pytest
    _raises = pytest.raises
except ImportError:
    @contextlib.contextmanager
    def _raises(exc_type):  # type: ignore[misc]
        try:
            yield
        except exc_type:
            pass
        else:
            raise AssertionError(f"{exc_type.__name__} was not raised")

from maintenance.archive_coordinator import ArchiveCoordinator
from maintenance.types import WasteCategory

from .conftest import FakeArchivableSource, make_candidate


def test_should_archive_known_category():
    coordinator = ArchiveCoordinator()
    candidate = make_candidate(category=WasteCategory.STALE_DIAGNOSTIC)

    assert coordinator.should_archive(candidate) is True


def test_should_not_archive_unconfigured_category():
    coordinator = ArchiveCoordinator()
    candidate = make_candidate(category=WasteCategory.DEAD_REFERENCE)

    assert coordinator.should_archive(candidate) is False


def test_archive_stores_payload_and_confirms_with_source():
    coordinator = ArchiveCoordinator()
    source = FakeArchivableSource("incidents")
    coordinator.register_source(source)
    candidate = make_candidate(
        "p1", source_component="incidents", category=WasteCategory.STALE_DIAGNOSTIC
    )

    entry = coordinator.archive(candidate)

    assert entry.storage_location.startswith("memory://")
    assert "p1" in source.confirmed
    assert coordinator.statistics()


def test_archive_without_registered_source_raises():
    coordinator = ArchiveCoordinator()
    candidate = make_candidate(category=WasteCategory.STALE_DIAGNOSTIC)

    with _raises(ValueError):
        coordinator.archive(candidate)
