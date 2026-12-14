"""runtime.models.identifiers: id types and small value objects shared
across every runtime subsystem. Kept dependency-free (stdlib only) so
every other runtime module can import from here without risk of a
circular import.
"""
from __future__ import annotations

import time
import uuid
from enum import Enum


def new_id(prefix: str) -> str:
    """`prefix_<12 hex chars>`, e.g. `msg_4f2a9c1d0b3e`. Matches the
    short-id style sam_application itself uses (see CognitiveEvent.id in
    brain/bus/cognitive_bus.py: `uuid.uuid4().hex[:8]`); 12 chars here
    only because runtime ids (sessions, messages) live longer and
    collide-checking matters more than terminal-output brevity.
    """
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def now() -> float:
    """Wall-clock unix timestamp. Distinct from the monotonic clock
    brain/bus/cognitive_bus.py uses internally for event ordering --
    runtime timestamps are for display and persistence, not for
    ordering events on the cognitive bus, so wall-clock is correct
    here even though it isn't there.
    """
    return time.time()


class InputModality(str, Enum):
    TEXT = "text"
    VOICE = "voice"
    COMMAND = "command"


class TurnRole(str, Enum):
    """Mirrors the `role` parameter Brain.think() already accepts
    (brain/brain.py: `async def think(self, user_input, role="user")`)
    plus "assistant" for the reply Brain returns and "system" for
    runtime-injected notices (e.g. "SAM restarted"). Not a new
    vocabulary Brain doesn't already use -- "user" and "assistant" are
    literally what working_memory.add_turn() is called with inside
    Brain.think() itself.
    """
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class RuntimeHealthStatus(str, Enum):
    """Deliberately the same three values as
    component_registry.contracts.health.HealthStatus (healthy/degraded/unhealthy)
    so runtime diagnostics that roll up component health don't invent a
    fourth vocabulary on top of the one sam-component_registry already defines.
    """
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
