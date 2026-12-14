"""Base interface for model runtime adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ModelAdapter(ABC):
    """Abstract runtime adapter executed by RuntimeManager."""

    @abstractmethod
    async def execute(self, request: Any) -> Any:
        """Execute a model request and return its output."""

    async def unload(self) -> None:
        """Release any loaded model resources."""

    async def health_check(self) -> tuple[bool, str]:
        """Return (healthy, detail) for this adapter."""
        return True, "ok"
