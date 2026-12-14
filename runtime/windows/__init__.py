"""Unified Windows integration layer for SAM."""
from __future__ import annotations

from .layer import WindowsIntegrationLayer, get_windows_layer
from .models import WindowsActionResult, audit_windows_action

__all__ = [
    "WindowsActionResult",
    "WindowsIntegrationLayer",
    "audit_windows_action",
    "get_windows_layer",
]
