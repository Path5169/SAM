from __future__ import annotations


import sys as _sys, os as _os
_dist_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
# components/resource_bus/ → import resource_bus as a package
if _dist_root not in _sys.path:
    _sys.path.insert(0, _dist_root)
import time

from resource_bus.tracking.delivery_tracker import DeliveryTracker
from resource_bus.resources.resource_factory import make_resource
from resource_bus.types import DeliveryMode, DeliveryPacket, DeliveryStatus, ComponentAddress, Priority, ResourceCategory

_PRODUCER = ComponentAddress("p", "Producer")


def _make_packet() -> DeliveryPacket:
    r = make_resource("knowledge_chunk", ResourceCategory.DIGESTIVE_NUTRIENT,
                      {"content": "x", "source": "s"}, _PRODUCER)
    return DeliveryPacket(
        packet_id=f"pkt-{id(r)}",
        resource=r,
        destinations=[],
        priority=Priority.NORMAL,
        mode=DeliveryMode.SINGLE,
        created_at=time.time(),
    )


def test_begin_tracking_adds_to_active():
    tracker = DeliveryTracker()
    pkt = _make_packet()
    tracker.begin_tracking(pkt)
    assert tracker.pending_count() == 1


def test_record_delivered_removes_from_active():
    tracker = DeliveryTracker()
    pkt = _make_packet()
    tracker.begin_tracking(pkt)
    tracker.record_delivered(pkt)
    assert tracker.pending_count() == 0
    assert tracker.total_delivered == 1


def test_record_failed_increments_counter():
    tracker = DeliveryTracker()
    pkt = _make_packet()
    tracker.begin_tracking(pkt)
    tracker.record_failed(pkt, "test_reason")
    assert tracker.total_failed == 1
    assert pkt.failure_reason == "test_reason"


def test_record_retry_increments_attempt_count():
    tracker = DeliveryTracker()
    pkt = _make_packet()
    tracker.begin_tracking(pkt)
    tracker.record_retry(pkt)
    assert pkt.attempt_count == 1
    assert tracker.total_retries == 1


def test_history_capped_at_max():
    from resource_bus.tracking.delivery_tracker import _MAX_RECORDS
    tracker = DeliveryTracker()
    for _ in range(_MAX_RECORDS + 10):
        pkt = _make_packet()
        tracker.begin_tracking(pkt)
        tracker.record_delivered(pkt)
    assert len(tracker.get_history(limit=_MAX_RECORDS + 100)) == _MAX_RECORDS


def test_get_history_respects_limit():
    tracker = DeliveryTracker()
    for _ in range(20):
        pkt = _make_packet()
        tracker.begin_tracking(pkt)
        tracker.record_delivered(pkt)
    assert len(tracker.get_history(limit=5)) == 5


def test_deferred_status():
    tracker = DeliveryTracker()
    pkt = _make_packet()
    tracker.begin_tracking(pkt)
    tracker.record_deferred(pkt)
    assert pkt.status == DeliveryStatus.DEFERRED
