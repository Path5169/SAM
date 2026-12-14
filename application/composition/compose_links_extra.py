"""application/composition/compose_links_extra.py

Wiring for subsystems that were built but never connected ("ghost" code).
Each link below existed as a finished shim/builder in ``cross_links*`` yet no
composition phase ever called it, so the subsystem ran isolated:

1. Reward   -> Brain awareness + EventBus propagation
              (``RewardAwarenessSinkForBrain`` / ``RewardSignalPropagatorForEventBus``;
              the default reward core is built at tier 0, before Brain/EventBus exist)
2. Memory   -> EventBus (``attach_memory_to_event_bus``): memory events were never published
3. Actuation outcomes -> Pain / Reward / SelfModel / EventBus
              (``HandExecutionGateway``; used for the fast-path reflexes)

Same convention as every other phase: failures are recorded on the CrossLinkReport
and never abort application assembly.
"""
from __future__ import annotations

import logging

_log = logging.getLogger("sam.application.compose")


def _add_edge(ns, dependent: str, depends_on: str) -> None:
    """Startup + operational edge so the dependency is up before its user."""
    if dependent not in ns.adapters or depends_on not in ns.adapters:
        return
    for kind in (ns.DependencyKind.OPERATIONAL, ns.DependencyKind.STARTUP):
        try:
            ns.skel.depend(ns.ComponentId(dependent), ns.ComponentId(depends_on), kind)
        except Exception as exc:  # noqa: BLE001 - duplicate edge etc.
            _log.debug("dependency %s -> %s (%s) not added: %r", dependent, depends_on, kind, exc)


def _compose_extra_links(ns) -> None:
    from . import cross_links as cl

    # 1. Reward <-> Brain / EventBus
    try:
        reward = ns.reward_core
        add_sink = getattr(reward, "add_awareness_sink", None)
        add_prop = getattr(reward, "add_propagator", None)
        if callable(add_sink) and callable(add_prop):
            sinks = getattr(reward, "_awareness_sinks", ())
            props = getattr(reward, "_propagators", ())
            if not any(isinstance(s, cl.RewardAwarenessSinkForBrain) for s in sinks):
                add_sink(cl.RewardAwarenessSinkForBrain(ns.brain_instance))
            if not any(isinstance(p, cl.RewardSignalPropagatorForEventBus) for p in props):
                add_prop(cl.RewardSignalPropagatorForEventBus(ns.event_bus_instance))
            _add_edge(ns, "reward", "event_bus")
            ns.report.wire("RewardCore -> Brain.perceive('reward_awareness') + EventBus reward.* signals")
        else:
            ns.report.defer("Reward -> Brain/EventBus",
                            "RewardCore does not expose add_awareness_sink/add_propagator")
    except Exception as exc:  # noqa: BLE001
        ns.report.skip("RewardCore -> Brain/EventBus", f"raised: {exc!r}")
        _log.warning("reward link failed (non-fatal): %s", exc)

    # 2. Memory -> EventBus
    try:
        cl.attach_memory_to_event_bus(ns.memory_core, ns.event_bus_instance)
        _add_edge(ns, "memory", "event_bus")
        ns.report.wire("MemoryCore events -> EventBus memory channel (attach_memory_to_event_bus was never called)")
    except Exception as exc:  # noqa: BLE001
        ns.report.skip("MemoryCore -> EventBus", f"raised: {exc!r}")
        _log.warning("memory event link failed (non-fatal): %s", exc)

    # 3. Actuation gateway
    ns.hand_gateway = None
    try:
        self_model_view = getattr(ns.self_core, "components", ns.self_core)
        ns.hand_gateway = cl.build_hand_gateway(
            ns.actuation_core, ns.event_bus_instance, ns.incidents_core, ns.reward_core, self_model_view)
        ns.report.wire("HandExecutionGateway(actuation) -> Pain/Reward/SelfModel/EventBus; "
                       "used by the fast-path reflexes so their outcomes are reported")
    except Exception as exc:  # noqa: BLE001
        ns.report.skip("HandExecutionGateway", f"raised: {exc!r}")
        _log.warning("hand gateway failed (non-fatal): %s", exc)
