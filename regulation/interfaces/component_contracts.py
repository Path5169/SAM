"""Contracts between the Regulation module and other components.

These are interfaces only. Implementations belong to the respective components.
The Regulation module depends on these abstractions and never imports a
concrete component class directly.
"""
from typing import Protocol
from ..influence.influence_engine import InfluenceSnapshot
from ..triggers.trigger_framework import TriggerEvent


class ModulationBus(Protocol):
    """Expected from the Event Bus: propagation of modulation signals.
    The Regulation module publishes through this; it does not implement
    transport, and it does not become a second communication layer."""

    def publish_influence(self, snapshot: InfluenceSnapshot) -> None: ...


class TriggerSink(Protocol):
    """What RegulationCore exposes for other components to call when they detect
    a condition worth regulating for. Threat Monitor, HealthSupervisor, Brain, and
    Diagnostics are the expected callers."""

    def submit_trigger(self, event: TriggerEvent) -> None: ...


class BrainModulationConsumer(Protocol):
    """Expected on the Brain side: a place to receive focus, exploration,
    and caution modulation. The Brain decides what to do with these values;
    the Regulation module never calls cognition directly."""

    def receive_cognitive_modulation(self, focus: float, exploration: float, caution: float) -> None: ...


class SensoryThresholdConsumer(Protocol):
    """Expected on the Perception side: perception sensitivity and noise
    tolerance inputs. The Regulation module does not interpret sensory
    meaning, only the gain and thresholds applied to it."""

    def receive_perception_modulation(self, sensitivity: float, noise_tolerance: float) -> None: ...


class ReflexSensitivityConsumer(Protocol):
    """Expected on the Reflex Engine side: a sensitivity gain applied to
    existing reflex thresholds. The Regulation module never defines or
    triggers reflexes itself."""

    def receive_reflex_sensitivity(self, sensitivity: float) -> None: ...


class ExecutionToneConsumer(Protocol):
    """Expected on the Actuation side: conservatism and pacing biases
    for execution. The Regulation module never initiates actions itself."""

    def receive_execution_tone(self, conservatism: float, pacing: float) -> None: ...
