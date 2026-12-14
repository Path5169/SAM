"""runtime.contracts.compat: documented compatibility patches, applied
once at runtime startup, for real bugs found while integration-testing
this package against the live application via `await brain.think(...)`.
Read this whole docstring before touching this file -- it explains
exactly what is patched, why, and why it is done here rather than in
application.composition or brain/ (formerly components/sam_brain_v2).

Both patches act on the *one* IBus implementation Brain actually holds
a reference to (cross_links.BrainBusAdapter, injected via
`Brain(bus=brain_bus)` in compose.py and captured by reference into
Goals/Perceiver/Executive/Action/Feedback/Learner/Prediction at
Brain.__init__ time -- see brain/brain.py). Because every region holds
that same object by identity, patching it once after construction
reaches all of them; there is no lower seam that doesn't mean editing
brain/brain.py or cross_links.py directly, and the brief is explicit
that neither should be modified or redesigned. Both patches are
therefore combined into one rebind of `bus.emit`/`bus.subscribe`
(patch_brain_bus, below) rather than two separate rebinds layered on
each other, since two independent monkey-patches of the same two
methods is exactly the kind of fragile composition this module should
not itself introduce.

BUG 1 -- Brain's urgency scale vs. EventBus's Priority range
-------------------------------------------------------------------
brain.perception.perceiver.Perceiver._urgency() returns an int on a
0-10 scale (its own comment: "Map modality / meta hints to bus
priority"; the default case returns 5) written against
brain.bus.cognitive_bus.CognitiveEvent's own convention ("1 = urgent /
10 = background", see that dataclass's field comment). That value is
passed untouched through brain.contracts.IBus.emit(..., priority=...)
into cross_links.BrainBusAdapter.emit(), which does
`Priority(priority)` against event_bus.events.event_types.Priority
-- an IntEnum with only five members, 0 through 4. Calling
`await brain.think("Hi SAM")` hits this on its very first line
(perceiver.ingest -> _urgency() -> 5 -> ValueError: 5 is not a valid
Priority) for ordinary text input. Reproduced with this package's own
changes fully reverted, calling brain.think() directly through
cross_links.BrainBusAdapter -- not introduced by runtime/.

BUG 2 -- Brain's internal Channel enum vs. str(Enum) and channel registration
-------------------------------------------------------------------------------
Brain's internal Channel enum (brain.bus.cognitive_bus.Channel --
PERCEPTION, ATTENTION, WORKING_MEM, EXECUTIVE, GOALS, ACTION,
FEEDBACK, LEARNING, KNOWLEDGE, IDENTITY) is `(str, Enum)`. Under Python
3.11/3.12, `str()` on a mixed-in str+Enum member returns
"Channel.PERCEPTION", not the intended value "perception" (confirmed:
`str(Channel.PERCEPTION) == "Channel.PERCEPTION"`, while
`Channel.PERCEPTION.value == "perception"`). cross_links.BrainBusAdapter
.subscribe()/.emit() both do `str(channel)` to turn Brain's enum into
the plain channel-name string EventBusPort expects, so every one
of Brain's nine internal channels arrives as the wrong, unregistered
string "Channel.<NAME>". Separately: even the correct values were
never registered on the real EventBus -- register_domain_channels()
(application/composition/communication/events.py) only registers
Brain's *external* cross-component vocabulary (brain/memory/reward/pain/
component_health/digestive/respiratory/sleep/skin), not Brain's nine
internal region-to-region channels, which were never anticipated to
leave Brain's own local CognitiveBus before a real Event Bus
existed (brain/brain.py's own comment: "internal fallback only").

THE FIX
-------
patch_brain_bus(brain_instance) rebinds `bus.subscribe` and `bus.emit`
exactly once each, on the one already-constructed BrainBusAdapter
instance, to: (a) convert a Brain Channel member via `.value` instead
of `str()`, registering each of the nine on the real EventBus on
first use if not already present; (b) clamp Brain's 0-10 priority
scale into EventBus's real 0-4 Priority range before constructing
the real Event. It changes no file under components/ or integration/,
defines no new class Brain or EventBus are unaware of, and is
applied once, at runtime startup (see orchestrator.bootstrap). If
sam_application's own cross_links.py is fixed upstream, this becomes a
documented no-op (the idempotency guard below) and can be deleted.
"""
from __future__ import annotations

import logging

logger = logging.getLogger("runtime.contracts.compat")


def _clamp_brain_priority(value: int) -> int:
    """Brain's own scale (CognitiveEvent comment: 1=urgent .. 10=background;
    Perceiver._urgency()'s real outputs are 1/2/3/5) folded into
    event_bus.events.event_types.Priority's real 0-4 range
    (BACKGROUND=0 .. INTERRUPT=4), preserving relative ordering: lower
    Brain numbers (more urgent, on Brain's scale) map to higher
    Priority numbers (more urgent, on EventBus's scale, which
    runs the opposite direction -- INTERRUPT=4 is most urgent there,
    BACKGROUND=0 least).
    """
    if value <= 1:
        return 4  # INTERRUPT
    if value == 2:
        return 3  # URGENT
    if value == 3:
        return 2  # ELEVATED
    if value == 4:
        return 1  # NORMAL
    return 0      # BACKGROUND (covers Perceiver's default-case 5, and anything higher)


def patch_brain_bus(brain_instance) -> bool:
    """Applies both fixes above to `brain_instance.bus` in one combined
    rebind. Returns True if patched, False if skipped (brain.bus isn't
    a recognizable BrainBusAdapter, or Brain's Channel enum / the real
    event_bus package aren't importable) -- callers should log
    the return value, not assume success. Idempotent: safe to call
    more than once on the same instance.
    """
    bus = getattr(brain_instance, "bus", None)
    if bus is None:
        logger.warning("patch_brain_bus: brain instance has no .bus attribute; skipped")
        return False

    if getattr(bus, "_runtime_compat_patched", False):
        return True

    ns = getattr(bus, "_ns", None)
    if ns is None:
        logger.warning("patch_brain_bus: bus has no ._ns attribute (not a cross_links.BrainBusAdapter?); skipped")
        return False

    try:
        from brain.bus.cognitive_bus import Channel as BrainChannel
    except ImportError:
        logger.warning("patch_brain_bus: brain.bus.cognitive_bus.Channel not importable; skipped")
        return False

    try:
        from event_bus.channels.channel import Channel as NSChannel
        from event_bus.events import factory
        from event_bus.events.event_types import ChannelKind, Priority as NSPriority
    except ImportError:
        logger.warning("patch_brain_bus: event_bus package not importable; skipped")
        return False

    registered: list[str] = []
    for member in BrainChannel:
        if not ns.channels.exists(member.value):
            ns.channels.register(NSChannel(member.value, ChannelKind.COGNITIVE, f"Brain internal channel: {member.name}"))
            registered.append(member.value)

    def _channel_str(channel) -> str:
        return channel.value if isinstance(channel, BrainChannel) else str(channel)

    def _priority_enum(priority):
        if isinstance(priority, NSPriority):
            return priority
        if isinstance(priority, int):
            return NSPriority(_clamp_brain_priority(priority))
        return NSPriority.NORMAL

    def patched_subscribe(channel, handler) -> None:
        ns.subscribe(bus.SUBSCRIBER_ID, _channel_str(channel), handler)

    async def patched_emit(channel, type, payload, source, priority) -> None:
        event = factory.broadcast(
            source=source, channel=_channel_str(channel), type=type, payload=payload,
            priority=_priority_enum(priority),
        )
        await ns.publish(event)

    bus.subscribe = patched_subscribe  # rebinds only on this instance, not the class
    bus.emit = patched_emit
    bus._runtime_compat_patched = True

    logger.info(
        "patched brain.bus (subscribe/emit): Channel.value instead of str(Channel), "
        "registered %d Brain-internal channels (%s), and clamped Brain's 0-10 priority "
        "scale into event_bus.Priority's 0-4 range (see runtime.contracts.compat docstring)",
        len(registered), registered,
    )
    return True
