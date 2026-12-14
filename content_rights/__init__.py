"""Content rights gate for publishing workflows."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .policy import RightsGatePolicy, load_policy


class ContentRightsDenied(PermissionError):
    """Raised when publishing rights requirements are not met."""


class RightsDecisionStatus(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


@dataclass
class SourceMaterial:
    title: str = ""
    owner: str = ""
    license: str = "original"
    url: str = ""


@dataclass
class PublishRightsRequest:
    visibility: str = "private"
    ownership_asserted: bool = False
    sources: list[SourceMaterial] = field(default_factory=list)


@dataclass
class RightsDecision:
    status: RightsDecisionStatus
    reason: str = ""


class RightsGate:
    def __init__(self, policy: RightsGatePolicy | None = None) -> None:
        self.policy = policy or load_policy()

    def evaluate(self, request: PublishRightsRequest) -> RightsDecision:
        if self.policy.mode == "permissive":
            return RightsDecision(RightsDecisionStatus.ALLOW, "permissive mode")
        if self.policy.require_ownership_assertion and not request.ownership_asserted:
            return RightsDecision(
                RightsDecisionStatus.DENY,
                "Ownership assertion is required before publishing.",
            )
        if any(str(getattr(src, "license", "")).strip().lower() in {"unlicensed", "none", "unknown"} for src in request.sources):
            return RightsDecision(
                RightsDecisionStatus.DENY,
                "Unlicensed source material is not permitted for publishing.",
            )
        order = {"private": 0, "unlisted": 1, "public": 2}
        if order.get(request.visibility, 2) > order.get(self.policy.require_human_approval_above, 0):
            return RightsDecision(
                RightsDecisionStatus.REQUIRE_APPROVAL,
                f"Visibility '{request.visibility}' requires human approval.",
            )
        return RightsDecision(RightsDecisionStatus.ALLOW, "rights check passed")


def default_gate() -> RightsGate:
    return RightsGate(load_policy())


__all__ = [
    "ContentRightsDenied",
    "PublishRightsRequest",
    "RightsDecision",
    "RightsDecisionStatus",
    "RightsGate",
    "RightsGatePolicy",
    "SourceMaterial",
    "default_gate",
    "load_policy",
]
