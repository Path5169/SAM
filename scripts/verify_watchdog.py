#!/usr/bin/env python3
"""Standalone, executable verification of the component watchdog (see
WATCHDOG.md). Exercises the real modified code -- no mocks of the
modules under test themselves:

  1. ComponentWatchdog._poll_once(): diffs application_health_summary() across
     two polls and only re-publishes components whose status changed.
  2. WatchdogLogHandler: a real logging.WARNING on a real logger
     produces exactly one WATCHDOG_ALERT event; a repeat within the
     throttle window produces zero more; an ignored-prefix logger
     produces zero.
  3. CommunicationBus._surface_delivery_failures(): a REAL
     event_bus.EventBus() instance, a subscriber that raises,
     and confirmation the failure lands on "component_health" with the
     right shape -- exercising the actual edited file end to end.

Run:
    python scripts/verify_watchdog.py
"""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

SAM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SAM_ROOT))
sys.path.insert(0, str(SAM_ROOT / "integration"))
sys.path.insert(0, str(SAM_ROOT / "core"))

FAILURES = []


def check(label: str, condition: bool, extra: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}" + (f" -- {extra}" if extra else ""))
    if not condition:
        FAILURES.append(label)


# Test 1 & 2: ComponentWatchdog polling/diff + WatchdogLogHandler
async def test_watchdog_poll_and_log_tap():
    from runtime.diagnostics.watchdog import ComponentWatchdog, WatchdogLogHandler

    # Fake adapters: minimal objects with a health_check() returning
    # something with .status/.detail, exactly what application_health_summary()
    # actually reads (see runtime/diagnostics/health.py). Only the
    # application side is faked here -- the watchdog, the diffing, and the
    # event construction are all the real code.
    def make_adapter(status: str, detail: str = ""):
        return SimpleNamespace(health_check=lambda: SimpleNamespace(status=status, detail=detail, metrics={}))

    adapters = {
        "brain": make_adapter("healthy"),
        "actuation": make_adapter("healthy"),
        "health_supervisor": make_adapter("healthy"),
    }
    fake_application = SimpleNamespace(adapters=adapters)

    published = []

    class FakeRouter:
        async def publish(self, event):
            published.append(event)

    fake_context = SimpleNamespace(application=fake_application, router=FakeRouter())

    watchdog = ComponentWatchdog(poll_interval=999)  # interval irrelevant; we call _poll_once() directly
    watchdog.attach(fake_context)

    await watchdog._poll_once()
    component_health_events = [e for e in published if e.kind.value == "component_health"]
    snapshot_events = [e for e in published if e.kind.value == "runtime_status"]
    check(
        "first poll publishes one COMPONENT_HEALTH per component (all new)",
        len(component_health_events) == 3,
        f"got {len(component_health_events)}",
    )
    check("first poll publishes exactly one RUNTIME_STATUS snapshot", len(snapshot_events) == 1, f"got {len(snapshot_events)}")
    check(
        "snapshot payload carries the real application_health_summary shape",
        snapshot_events[0].payload.get("type") == "watchdog_snapshot" and snapshot_events[0].payload.get("total_count") == 3,
        str(list(snapshot_events[0].payload.keys())),
    )

    published.clear()
    adapters["actuation"] = make_adapter("unhealthy", detail="simulated action failure")
    fake_application.adapters = adapters
    await watchdog._poll_once()
    component_health_events_2 = [e for e in published if e.kind.value == "component_health"]
    check(
        "second poll (one component changed) publishes exactly ONE COMPONENT_HEALTH event",
        len(component_health_events_2) == 1,
        f"got {len(component_health_events_2)}: {[e.payload.get('componentId') for e in component_health_events_2]}",
    )
    if component_health_events_2:
        p = component_health_events_2[0].payload
        check(
            "the changed event is for actuation, unhealthy, with previousStatus healthy",
            p.get("componentId") == "actuation" and p.get("status") == "unhealthy" and p.get("previousStatus") == "healthy",
            str(p),
        )

    published.clear()
    await watchdog._poll_once()  # nothing changed this time
    component_health_events_3 = [e for e in published if e.kind.value == "component_health"]
    check("third poll (nothing changed) publishes zero COMPONENT_HEALTH events", len(component_health_events_3) == 0, f"got {len(component_health_events_3)}")

    # WatchdogLogHandler
    published.clear()

    class FakeRouterSync:
        def publish_soon(self, event):
            published.append(event)

    log_context = SimpleNamespace(router=FakeRouterSync())
    handler = WatchdogLogHandler(log_context, level=logging.WARNING)
    test_logger = logging.getLogger("sam.test.fake_component")
    test_logger.addHandler(handler)
    test_logger.setLevel(logging.DEBUG)
    test_logger.propagate = False

    test_logger.warning("simulated component warning: disk nearly full")
    check("one WARNING log produces exactly one WATCHDOG_ALERT", len(published) == 1, f"got {len(published)}")
    if published:
        p = published[0].payload
        check(
            "alert payload has the logger name and message",
            p.get("logger") == "sam.test.fake_component" and "disk nearly full" in p.get("message", ""),
            str(p),
        )

    published.clear()
    test_logger.warning("simulated component warning: disk nearly full")  # identical message, within throttle window
    check("an identical repeat within the throttle window is suppressed", len(published) == 0, f"got {len(published)}")

    published.clear()
    ignored_logger = logging.getLogger("asyncio.some_submodule")
    ignored_logger.propagate = False
    ignored_logger.addHandler(handler)
    ignored_logger.warning("noise that should never surface")
    check("an ignored-prefix logger (asyncio.*) produces zero alerts", len(published) == 0, f"got {len(published)}")

    test_logger.removeHandler(handler)
    ignored_logger.removeHandler(handler)


# Test 3: real CommunicationBus surfaces a real subscriber failure
async def test_bus_surfaces_delivery_failure():
    from event_bus import EventBus
    from event_bus.events import factory
    from event_bus.events.event_types import ChannelKind
    from event_bus.channels.channel import Channel

    ns = EventBus()
    ns.register_channel(Channel(name="test_channel", kind=ChannelKind.COGNITIVE, description="test-only channel"))
    ns.register_channel(Channel(name="component_health", kind=ChannelKind.DIAGNOSTIC, description="watchdog test"))
    await ns.activate()

    received = []
    ns.subscribe("watchdog_listener", "component_health", lambda event: received.append(event))

    def flaky_handler(event):
        raise ValueError("simulated component failure")

    ns.subscribe("flaky_component", "test_channel", flaky_handler)

    await ns.publish(factory.broadcast(source="test", channel="test_channel", type="test.trigger", payload={}))
    await asyncio.sleep(0.3)  # let the bus's own worker loop process both the trigger and the resulting component_health broadcast

    check("a subscriber exception produces exactly one component_health broadcast", len(received) == 1, f"got {len(received)}")
    if received:
        p = received[0].payload
        check(
            "the broadcast identifies the failing component and the real exception",
            p.get("componentId") == "flaky_component" and p.get("status") == "unhealthy" and "simulated component failure" in p.get("detail", ""),
            str(p),
        )

    await ns.suspend()


async def main():
    await test_watchdog_poll_and_log_tap()
    await test_bus_surfaces_delivery_failure()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} CHECK(S) FAILED:")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("ALL CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
