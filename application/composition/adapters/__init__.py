"""application.composition.adapters

One adapter per component: each wraps a real core instance in the complete
``component_registry.contracts.Component`` protocol (lifecycle, health,
registration, communication eligibility) so the ComponentRegistry can admit,
order, start, monitor and stop it.

Imports are lazy so importing this package never pulls in every core.
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    "BaseComponentAdapter": "_base",
    "ComponentRegistryAdapter": "component_registry",
    "EventBusAdapter": "event_bus",
    "RegulationAdapter": "regulation",
    "IncidentsAdapter": "incidents",
    "RewardAdapter": "reward",
    "build_default_reward_core": "reward",
    "SelfModelAdapter": "self_model",
    "SecurityAdapter": "security",
    "ResourceBusAdapter": "resource_bus",
    "MaintenanceAdapter": "maintenance",
    "ActuationAdapter": "actuation",
    "MemorySystemAdapter": "memory",
    "ThreatMonitorAdapter": "threat_monitor",
    "ReflexEngineAdapter": "reflex_engine",
    "HealthAdapter": "health",
    "BrainAdapter": "brain",
    "KnowledgeGraphAdapter": "knowledge_graph",
    "IngestionAdapter": "ingestion",
    "IOGatewayAdapter": "io_gateway",
    "IdleCycleAdapter": "idle_cycle",
    "PerceptionSystemAdapter": "perception",
    "CognitiveEvolutionAdapter": "cognition",
    "ProgrammingCortexAdapter": "programming",
    "VisualCortexAdapter": "visual",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{module}"), name)
