"""Interfaces the Self Model expects other components to satisfy.

The Self Model does NOT implement any of this behavior. Each Protocol
below is a deferred contract: whichever component owns the underlying
capability is responsible for producing values that satisfy it and
pushing them through the Event Bus. The Self Model only consumes
the resulting data.

Concretely, this resolves several "who owns this?" questions raised by
the design brief without the Self Model absorbing them:

- Threat Monitor  -> threat analysis stays in Threat Monitor.
  ComponentHealthReporter lets it tell the Self Model "I am degraded" without
  the Self Model knowing *why* or performing any analysis itself. Because
  Threat Monitor is a TypeScript component, the contract is intentionally
  primitive-only (plain strings/enums) so it is trivial to satisfy from
  any language at the Event Bus boundary.
- Regulation -> regulation stays in Regulation.
  StateSignalSource lets it report a regulatory mode as a state signal
  without the Self Model regulating anything.
- Circulatory / Respiratory / Ingestions -> distribution, exchange,
  and knowledge-processing stay where they are. ResourceReporter lets
  each describe its own capacity/usage without the Self Model measuring
  or managing resources directly.
- Pain / Reward / Sleep / Lymphatic / Securitys -> distress generation,
  reinforcement, recovery management, cleanup, and boundary management
  all stay in their owning components. StateSignalSource is the single,
  uniform channel each uses to inform the Self Model of an observation.
"""

from typing import Protocol, runtime_checkable

from self_model.core.types import ComponentHealth, ComponentStatus, ResourceReading, StateSignal


@runtime_checkable
class ComponentHealthReporter(Protocol):
    """Anything capable of reporting its own health/status. Owned by each
    individual component: the Self Model never decides another component's health."""

    def get_component_id(self) -> str: ...
    def get_health(self) -> ComponentHealth: ...
    def get_status(self) -> ComponentStatus: ...


@runtime_checkable
class StateSignalSource(Protocol):
    """A source of activity/health signals: Sleep, Pain, Reward, Endocrine,
    Skin, and Lymphatic systems all satisfy this rather than the Self Model
    inferring their internal state itself."""

    def emit_state_signal(self) -> StateSignal: ...


@runtime_checkable
class ResourceReporter(Protocol):
    """A source of resource readings: Circulatory, Respiratory, and
    Digestive systems satisfy this rather than the Self Model measuring
    resources directly."""

    def report_resource(self) -> ResourceReading: ...
