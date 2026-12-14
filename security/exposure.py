"""Exposure Manager: governs what the application shows externally.

This is a distinct question from whether a request is permitted to *act*
(Access Control Engine). A capability can be invokable but its result
still subject to visibility rules: e.g. a status summary that's public in
outline but whose detail is protected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from security.models import ExposureDecision, ExposureLevel, ExposureQuery, TrustLevel, trust_meets_minimum

_VISIBILITY_REQUIREMENT: dict[ExposureLevel, TrustLevel] = {
    ExposureLevel.PUBLIC: TrustLevel.BLOCKED,  # visible to anyone, even unverified
    ExposureLevel.LIMITED: TrustLevel.LIMITED,
    ExposureLevel.PROTECTED: TrustLevel.VERIFIED,
    ExposureLevel.PRIVATE: TrustLevel.TRUSTED,
}


@dataclass(slots=True)
class ExposureProfile:
    resource_id: str
    level: ExposureLevel
    minimized_view: dict[str, Any] | None = None


class ExposureManager:
    def __init__(self) -> None:
        self._profiles: dict[str, ExposureProfile] = {}
        self._reduced_mode: bool = False

    def register_resource(self, profile: ExposureProfile) -> None:
        self._profiles[profile.resource_id] = profile

    def enter_reduced_exposure(self) -> None:
        """Used during sleep, suspension, or shutdown: only PUBLIC surface
        remains visible, regardless of requester trust."""
        self._reduced_mode = True

    def exit_reduced_exposure(self) -> None:
        self._reduced_mode = False

    @property
    def is_reduced(self) -> bool:
        return self._reduced_mode

    def evaluate(self, query: ExposureQuery) -> ExposureDecision:
        profile = self._profiles.get(query.resource_id)
        if profile is None:
            return ExposureDecision(
                resource_id=query.resource_id,
                visible=False,
                exposure_level=ExposureLevel.PRIVATE,
                reason="unregistered resource defaults to private",
            )

        if self._reduced_mode and profile.level is not ExposureLevel.PUBLIC:
            return ExposureDecision(
                resource_id=query.resource_id,
                visible=False,
                exposure_level=profile.level,
                reason="reduced exposure mode active; only public surface remains",
            )

        required = _VISIBILITY_REQUIREMENT[profile.level]
        visible = trust_meets_minimum(query.requester_trust, required)
        reason = (
            f"trust '{query.requester_trust}' satisfies exposure level '{profile.level}'"
            if visible
            else f"trust '{query.requester_trust}' below '{required}' required for '{profile.level}'"
        )
        return ExposureDecision(query.resource_id, visible, profile.level, reason)

    def public_surface(self) -> list[str]:
        return [r.resource_id for r in self._profiles.values() if r.level is ExposureLevel.PUBLIC]

    def minimize(self, resource_id: str) -> dict[str, Any] | None:
        """Return the pre-defined data-minimized view of a resource, used for
        safe disclosure instead of exposing the full internal payload."""
        profile = self._profiles.get(resource_id)
        return profile.minimized_view if profile else None
