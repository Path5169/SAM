"""Domain event channels bridged between application EventBus and runtime EventRouter."""
from __future__ import annotations

from typing import Any

ALL_DOMAIN_CHANNELS: tuple[str, ...] = (
    "brain",
    "memory",
    "component_health",
    "knowledge_acquisition",
)


def register_domain_channels(event_bus: Any) -> list[str]:
    """Ensure all standard domain channels exist on the application event bus."""
    registered: list[str] = []
    channels = getattr(event_bus, "channels", None)
    if channels is None:
        return registered
    for name in ALL_DOMAIN_CHANNELS:
        if hasattr(channels, "register") and not channels.exists(name):
            channels.register(name)
        registered.append(name)
    return registered
