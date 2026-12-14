"""Models and audit logging for the unified Windows integration layer."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config.app_paths import data_root
from security.redaction import redact_structure

logger = logging.getLogger("sam.windows")


@dataclass
class WindowsActionResult:
    """Structured result for any Windows system or desktop operation."""

    success: bool
    action: str
    verified: bool = False
    data: Any = None
    error: str = ""
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "action": self.action,
            "verified": self.verified,
            "data": self.data,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 2),
            "metadata": self.metadata,
        }


def audit_windows_action(
    action: str,
    *,
    params: dict[str, Any] | None = None,
    success: bool,
    verified: bool = False,
    error: str = "",
) -> None:
    """Append a redacted JSONL audit record to data/audit.log."""
    try:
        log_path = data_root() / "data" / "audit.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": time.time(),
            "subsystem": "windows",
            "action": action,
            "params": redact_structure(params or {}),
            "success": bool(success),
            "verified": bool(verified),
            "error": str(error or "")[:300],
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.debug("Windows audit log write failed (non-fatal): %s", exc)
