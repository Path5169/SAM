from datetime import timedelta

from maintenance.reclamation_manager import ResourceReclamationManager
from maintenance.types import ReclamationCandidate

from .conftest import FakeResourceOwner, utc_now


def make_candidate(idle_minutes: float, resource_id="r1", owner="cache_pool"):
    return ReclamationCandidate(
        candidate_id="rc1",
        owner_name=owner,
        resource_id=resource_id,
        description="idle cache",
        idle_since=utc_now() - timedelta(minutes=idle_minutes),
    )


def test_plan_excludes_resources_not_idle_long_enough():
    manager = ResourceReclamationManager(minimum_idle_seconds=600)
    owner = FakeResourceOwner("cache_pool", [make_candidate(idle_minutes=1)])
    manager.register_owner(owner)

    assert manager.plan() == []


def test_plan_includes_sufficiently_idle_resources():
    manager = ResourceReclamationManager(minimum_idle_seconds=60)
    owner = FakeResourceOwner("cache_pool", [make_candidate(idle_minutes=30)])
    manager.register_owner(owner)

    plan = manager.plan()

    assert len(plan) == 1


def test_run_cycle_reclaims_planned_resources():
    manager = ResourceReclamationManager(minimum_idle_seconds=60)
    owner = FakeResourceOwner("cache_pool", [make_candidate(idle_minutes=30)])
    manager.register_owner(owner)

    report = manager.run_cycle()

    assert report.outcomes[0].succeeded
    assert "r1" in owner.released


def test_reclaim_with_unknown_owner_fails_safely():
    manager = ResourceReclamationManager()
    candidate = make_candidate(idle_minutes=30, owner="ghost_owner")

    outcome = manager.reclaim(candidate)

    assert outcome.succeeded is False
