"""Exceptions raised by the Security module.

All exceptions are boundary-related by definition: the Security module has no
business logic outside of protecting and exposing the application's surface.
"""


class SecurityError(Exception):
    """Base class for all Security module errors."""


class BoundaryViolationError(SecurityError):
    """Raised when a request crosses the boundary in a way that breaks the
    boundary's own integrity rules (e.g. mismatched direction)."""


class AccessDeniedError(SecurityError):
    """Raised when code paths require a hard failure on denied access,
    rather than the default soft AccessDecision(approved=False)."""


class PrivacyViolationError(SecurityError):
    """Raised when a caller insists on strict privacy enforcement and the
    requester's trust does not meet the bar for a protected field."""


class ExposureDeniedError(SecurityError):
    """Raised when code paths require a hard failure on denied exposure,
    rather than the default soft ExposureDecision(visible=False)."""
