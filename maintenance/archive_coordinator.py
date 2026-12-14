"""Archive Coordinator.

Decides what should be archived instead of deleted, and coordinates the
mechanics of archiving. The Maintenance System is not long-term memory: it
delegates actual payload storage to an injected ArchiveStorageBackend and
only owns the metadata describing what was archived, where, and under
what retention policy.
"""

from __future__ import annotations

import logging
import uuid
from typing import Sequence

from .interfaces import ArchivableSource, ArchiveStorageBackend
from .types import (
    ArchiveEntry,
    ArchiveRetentionTier,
    RetentionPolicy,
    WasteCandidate,
    WasteCategory,
)

logger = logging.getLogger(__name__)

DEFAULT_RETENTION_BY_CATEGORY: dict[WasteCategory, RetentionPolicy] = {
    WasteCategory.STALE_DIAGNOSTIC: RetentionPolicy(
        ArchiveRetentionTier.MEDIUM_TERM,
        retain_for_days=180,
        description="diagnostic history kept for trend analysis",
    ),
    WasteCategory.ABANDONED_WORKFLOW: RetentionPolicy(
        ArchiveRetentionTier.SHORT_TERM,
        retain_for_days=30,
        description="abandoned workflows kept briefly for post-mortems",
    ),
}


class InMemoryArchiveStorage:
    """Minimal default backend, suitable for development and tests.

    Production deployments should inject a durable ArchiveStorageBackend.
    """

    def __init__(self) -> None:
        self._store: dict[str, bytes] = {}

    def store(self, key: str, payload: bytes) -> str:
        self._store[key] = payload
        return f"memory://{key}"

    def retrieve(self, key: str) -> bytes:
        return self._store[key]

    def exists(self, key: str) -> bool:
        return key in self._store


class ArchiveCoordinator:
    def __init__(
        self,
        storage: ArchiveStorageBackend | None = None,
        retention_by_category: dict[WasteCategory, RetentionPolicy] | None = None,
        default_retention: RetentionPolicy | None = None,
    ) -> None:
        self._storage: ArchiveStorageBackend = storage or InMemoryArchiveStorage()
        self._retention_by_category = dict(
            retention_by_category or DEFAULT_RETENTION_BY_CATEGORY
        )
        self._default_retention = default_retention or RetentionPolicy(
            ArchiveRetentionTier.SHORT_TERM,
            retain_for_days=14,
            description="fallback retention for uncategorized archive candidates",
        )
        self._sources: dict[str, ArchivableSource] = {}
        self._entries: list[ArchiveEntry] = []

    def register_source(self, source: ArchivableSource) -> None:
        self._sources[source.component_name()] = source

    def set_retention_for_category(
        self, category: WasteCategory, policy: RetentionPolicy
    ) -> None:
        self._retention_by_category[category] = policy

    def should_archive(self, candidate: WasteCandidate) -> bool:
        return candidate.category in self._retention_by_category

    def archive(self, candidate: WasteCandidate) -> ArchiveEntry:
        source = self._sources.get(candidate.source_component)
        if source is None:
            raise ValueError(
                f"no ArchivableSource registered for component '{candidate.source_component}'"
            )

        payload = source.export_for_archive(candidate.candidate_id)
        retention = self._retention_by_category.get(
            candidate.category, self._default_retention
        )
        key = (
            f"{candidate.source_component}/{candidate.category.name}/"
            f"{candidate.candidate_id}"
        )
        location = self._storage.store(key, payload)

        entry = ArchiveEntry(
            entry_id=str(uuid.uuid4()),
            candidate=candidate,
            storage_location=location,
            retention=retention,
            retrieval_metadata={"storage_key": key, "size_bytes": len(payload)},
        )
        self._verify(entry)
        source.confirm_archived(candidate.candidate_id)
        self._entries.append(entry)
        logger.info("Archived %s from %s", candidate.candidate_id, candidate.source_component)
        return entry

    def _verify(self, entry: ArchiveEntry) -> None:
        key = entry.retrieval_metadata["storage_key"]
        if not self._storage.exists(key):
            raise RuntimeError(f"archive verification failed for key '{key}'")

    def history(self) -> Sequence[ArchiveEntry]:
        return tuple(self._entries)

    def statistics(self) -> dict[str, int]:
        by_tier: dict[str, int] = {}
        for entry in self._entries:
            tier_name = entry.retention.tier.name
            by_tier[tier_name] = by_tier.get(tier_name, 0) + 1
        return by_tier
