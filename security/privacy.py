"""Privacy Layer: the last line of defense for internal application information.

Even when Access Control approves a request and Exposure approves visibility
of a resource, the Privacy Layer ensures any sensitive fields inside the
payload are shielded before crossing the boundary. It operates at the field
level, beneath the resource-level decisions made by the Exposure Manager.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from security.exceptions import PrivacyViolationError
from security.models import TrustLevel, trust_meets_minimum


@dataclass(slots=True)
class PrivacyClassification:
    field_name: str
    minimum_trust: TrustLevel
    redacted_value: Any = "<redacted>"


class PrivacyLayer:
    def __init__(self) -> None:
        self._classifications: dict[str, PrivacyClassification] = {}

    def classify(self, classification: PrivacyClassification) -> None:
        self._classifications[classification.field_name] = classification

    def is_protected(self, field_name: str) -> bool:
        return field_name in self._classifications

    def shield(self, payload: dict[str, Any], requester_trust: TrustLevel) -> dict[str, Any]:
        """Return a copy of `payload` with any field below the requester's
        trust replaced by its redacted placeholder. Unclassified fields pass
        through untouched: classify anything sensitive explicitly."""
        shielded: dict[str, Any] = {}
        for key, value in payload.items():
            rule = self._classifications.get(key)
            if rule is None or trust_meets_minimum(requester_trust, rule.minimum_trust):
                shielded[key] = value
            else:
                shielded[key] = rule.redacted_value
        return shielded

    def enforce_strict(self, field_name: str, requester_trust: TrustLevel) -> None:
        """Raise instead of redact, for paths where partial disclosure isn't
        acceptable (e.g. handing raw internal component state to a caller)."""
        rule = self._classifications.get(field_name)
        if rule is not None and not trust_meets_minimum(requester_trust, rule.minimum_trust):
            raise PrivacyViolationError(
                f"'{field_name}' requires trust '{rule.minimum_trust}', got '{requester_trust}'"
            )
