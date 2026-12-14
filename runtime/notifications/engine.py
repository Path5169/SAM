"""runtime/notifications/engine.py

Proactive notification engine for SAM's Living Command Center.

Handles priority levels, deduplication, rate limiting, persistence, and
explicit explanations (`why`) for why SAM surfaced an alert to the user.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from config.app_paths import data_root

logger = logging.getLogger("sam.runtime.notifications")

PRIORITY_ORDER = {"low": 1, "normal": 2, "high": 3, "urgent": 4}


@dataclass(slots=True)
class NotificationRecord:
    id: str
    title: str
    message: str
    why: str
    source: str
    category: str = "system"  # "email" | "calendar" | "social" | "task" | "integration" | "system"
    priority: str = "normal"  # "low" | "normal" | "high" | "urgent"
    created_at: float = field(default_factory=time.time)
    read: bool = False
    dismissed: bool = False
    dedup_key: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NotificationEngine:
    """Rate-limited, deduplicated proactive notification manager."""

    def __init__(
        self,
        store_path: Path | None = None,
        *,
        dedup_window_seconds: float = 300.0,
        max_per_minute: int = 10,
        max_history: int = 200,
        on_emit: Callable[[NotificationRecord], Awaitable[None] | None] | None = None,
    ) -> None:
        self._store_path = store_path or (data_root() / "data" / "notifications.json")
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        self._dedup_window = dedup_window_seconds
        self._max_per_minute = max_per_minute
        self._max_history = max_history
        self._on_emit = on_emit
        self._records: list[NotificationRecord] = []
        self._recent_dedup: dict[str, float] = {}
        self._recent_emit_times: list[float] = []
        self._load()

    def set_emitter(self, on_emit: Callable[[NotificationRecord], Awaitable[None] | None]) -> None:
        self._on_emit = on_emit

    def _load(self) -> None:
        if not self._store_path.exists():
            return
        try:
            raw = json.loads(self._store_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._records = [
                    NotificationRecord(**item)
                    for item in raw[-self._max_history :]
                    if isinstance(item, dict) and "id" in item and "title" in item
                ]
        except Exception as exc:
            logger.warning("Failed to load notifications history: %r", exc)

    def _save(self) -> None:
        try:
            tmp = self._store_path.with_suffix(".tmp")
            payload = [r.to_dict() for r in self._records[-self._max_history :]]
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self._store_path)
        except Exception as exc:
            logger.warning("Failed to save notifications history: %r", exc)

    def _is_rate_limited(self, priority: str, now: float) -> bool:
        if priority == "urgent":
            return False
        self._recent_emit_times = [t for t in self._recent_emit_times if now - t < 60.0]
        return len(self._recent_emit_times) >= self._max_per_minute

    async def notify(
        self,
        *,
        title: str,
        message: str,
        why: str,
        source: str,
        category: str = "system",
        priority: str = "normal",
        dedup_key: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> NotificationRecord | None:
        """Emit a proactive notification if not deduplicated or rate-limited."""
        now = time.time()
        norm_priority = priority if priority in PRIORITY_ORDER else "normal"
        effective_dedup = dedup_key or f"{source}:{category}:{title}"

        last_seen = self._recent_dedup.get(effective_dedup)
        if last_seen is not None and (now - last_seen) < self._dedup_window:
            return None

        if self._is_rate_limited(norm_priority, now):
            logger.info("Notification rate-limited: %s (%s)", title, source)
            return None

        record = NotificationRecord(
            id=f"ntf-{uuid.uuid4().hex[:10]}",
            title=title,
            message=message,
            why=why,
            source=source,
            category=category,
            priority=norm_priority,
            created_at=now,
            dedup_key=effective_dedup,
            metadata=metadata or {},
        )
        self._recent_dedup[effective_dedup] = now
        self._recent_emit_times.append(now)
        self._records.append(record)
        if len(self._records) > self._max_history:
            self._records = self._records[-self._max_history :]
        self._save()

        if self._on_emit is not None:
            try:
                res = self._on_emit(record)
                if hasattr(res, "__await__"):
                    await res
            except Exception as exc:
                logger.warning("Notification emitter callback failed: %r", exc)
        return record

    def list_notifications(self, *, include_dismissed: bool = False, limit: int = 50) -> list[dict[str, Any]]:
        items = [
            r for r in reversed(self._records)
            if include_dismissed or not r.dismissed
        ]
        return [r.to_dict() for r in items[:limit]]

    def unread_count(self) -> int:
        return sum(1 for r in self._records if not r.dismissed and not r.read)

    def mark_read(self, notification_id: str | None = None) -> int:
        changed = 0
        for r in self._records:
            if notification_id is None or r.id == notification_id:
                if not r.read:
                    r.read = True
                    changed += 1
        if changed:
            self._save()
        return changed

    def dismiss(self, notification_id: str | None = None) -> int:
        changed = 0
        for r in self._records:
            if notification_id is None or r.id == notification_id:
                if not r.dismissed:
                    r.dismissed = True
                    r.read = True
                    changed += 1
        if changed:
            self._save()
        return changed
