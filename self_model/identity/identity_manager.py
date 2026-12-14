"""Identity Manager: persistent self-recognition for SAM.

Identity is not authentication: this module never validates credentials
or grants access. It only maintains and reports who the application is, and
that the application's name has stayed continuous across boots.
"""

import threading
from dataclasses import replace
from typing import Any, Mapping

from self_model.core.types import IdentityRecord, new_id, utc_now


class IdentityManager:
    def __init__(
        self,
        application_name: str = "SAM",
        application_id: str | None = None,
        version: str = "0.1.0",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._record = IdentityRecord(
            application_name=application_name,
            application_id=application_id or new_id(),
            instance_id=new_id(),
            version=version,
            created_at=utc_now(),
            boot_count=0,
            metadata=dict(metadata or {}),
        )

    def get_identity(self) -> IdentityRecord:
        with self._lock:
            return self._record

    def recognize(self, claimed_name: str) -> bool:
        """Self-recognition, not authentication: does this name refer to me?"""
        with self._lock:
            return claimed_name.strip().lower() == self._record.application_name.lower()

    def record_boot(self) -> IdentityRecord:
        with self._lock:
            self._record = replace(
                self._record,
                instance_id=new_id(),
                boot_count=self._record.boot_count + 1,
            )
            return self._record

    def update_metadata(self, key: str, value: Any) -> IdentityRecord:
        with self._lock:
            new_metadata = dict(self._record.metadata)
            new_metadata[key] = value
            self._record = replace(self._record, metadata=new_metadata)
            return self._record

    def set_version(self, version: str) -> IdentityRecord:
        with self._lock:
            self._record = replace(self._record, version=version)
            return self._record
