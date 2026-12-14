"""runtime.contracts.application: the seam between runtime and the
application produced by application.composition.compose.compose_application().

This is intentionally a thin Protocol over the *real* ApplicationComposition
dataclass (application/composition/compose.py), not a redefinition of
it. runtime never constructs components, never imports component packages
directly, and never reaches past application.adapters[...].instance into
component internals except through the same public methods
application/composition's own cross_links.py already uses (e.g.
Brain.think(), event_bus.subscribe()/publish()). If a method used
here doesn't exist on the real object, that is a real integration gap
to fix in this contract or in sam_application -- not something to route
around with a guess.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ApplicationCompositionLike(Protocol):
    """Matches application.composition.compose.ApplicationComposition's real shape:
    component_registry, adapters (dict[str, BaseComponentAdapter]), cross_links,
    bridges, presentation_push_api. Declared as a Protocol (not
    imported directly) so runtime can be type-checked and unit-tested
    without sam_application on the import path -- the real object already
    satisfies this structurally.
    """
    component_registry: Any
    adapters: dict
    bridges: dict
    presentation_push_api: Any | None


def get_brain_instance(application: ApplicationCompositionLike) -> Any:
    """The real brain.Brain instance, unwrapped from BrainAdapter.
    Raises KeyError with a clear message if Brain was never admitted --
    that is a composition failure the caller needs to see, not
    something to silently fall back from.
    """
    adapter = application.adapters.get("brain")
    if adapter is None:
        raise RuntimeComponentMissingError("brain")
    return adapter.instance


def get_event_bus_instance(application: ApplicationCompositionLike) -> Any:
    adapter = application.adapters.get("event_bus")
    if adapter is None:
        raise RuntimeComponentMissingError("event_bus")
    return adapter.instance


def get_model_gateway(application: ApplicationCompositionLike) -> Any | None:
    """The application-facing model_orchestrator.gateway.ModelGateway
    instance, or None if model_orchestrator composition failed/was
    skipped (see compose_tiers._compose_model_orchestrator's own
    try/except-and-continue -- that tier is optional and every other
    tier degrades gracefully without it, same convention here).

    Unlike get_brain_instance() and friends, this does NOT go through
    application.adapters -- ModelGateway was never wrapped in a
    BaseComponentAdapter (see application/composition/compose.py's
    ApplicationComposition dataclass: model_gateway is a plain field
    on the composition object itself, not an admitted component).
    Returning None on a genuinely missing attribute, rather than
    raising RuntimeComponentMissingError like the adapter-backed
    getters, matches the actual optionality here: this exists to let
    ChatRuntime attempt task-aware routing/image-generation dispatch
    ONLY when the gateway is available, never to assert it must be.
    """
    return getattr(application, "model_gateway", None)


def get_memory_instance(application: ApplicationCompositionLike) -> Any:
    """The standalone memory component's MemoryCore -- NOT the same
    object as brain.working_memory / brain.long_term_memory. See
    runtime.contracts.memory for why this distinction is load-bearing.
    """
    adapter = application.adapters.get("memory")
    if adapter is None:
        raise RuntimeComponentMissingError("memory")
    return adapter.instance


def get_presentation_push_api(application: ApplicationCompositionLike) -> Any | None:
    """Always None: presentation_system was removed entirely
    (biological-metaphor dissolution pass, 2026-09-03) -- it was a
    browser-only visualization component (FastAPI/WebSocket backend +
    Three.js client) with no consumer left. Kept as a function, rather
    than deleted along with its call sites, so runtime/chat and
    runtime/voice don't need their own None-checks removed and
    re-added if a real presentation consumer is ever wired back in --
    Presentation was always documented as visualization-only, not
    load-bearing for cognition, so this degrades exactly the same way
    it always has.
    """
    return getattr(application, "presentation_push_api", None)


def get_component_health(application: ApplicationCompositionLike, component_id: str) -> Any | None:
    adapter = application.adapters.get(component_id)
    if adapter is None:
        return None
    return adapter.health_check()


class RuntimeComponentMissingError(RuntimeError):
    """Raised when runtime needs an component adapter that was never
    admitted into the ComponentRegistry -- i.e. compose_application() itself
    didn't build it. Distinct from an component being *unhealthy* (which
    health_check() reports without raising, per HealthContract's own
    contract: "Must never raise: a failing health check is data, not
    an exception").
    """
    def __init__(self, component_id: str) -> None:
        super().__init__(
            f"component '{component_id}' was not admitted into the composed application "
            f"(application.adapters has no entry for it). This is a composition-time "
            f"problem, not a runtime/transient one -- check application.composition.compose."
        )
        self.component_id = component_id
