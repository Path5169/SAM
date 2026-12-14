from self_model.core.types import LimitationDescriptor, LimitationSeverity
from self_model.limitation.limitation_registry import LimitationRegistry


def _descriptor(
    limitation_id: str = "threat_monitor.degraded_scanning",
    source_component: str = "threat_monitor",
    severity: LimitationSeverity = LimitationSeverity.RESTRICTED,
    related_capability_id: str | None = None,
) -> LimitationDescriptor:
    return LimitationDescriptor(
        limitation_id=limitation_id,
        description="Threat scanning running in reduced capacity mode",
        source_component=source_component,
        severity=severity,
        related_capability_id=related_capability_id,
    )


def test_register_and_get() -> None:
    registry = LimitationRegistry()
    registry.register(_descriptor())

    found = registry.get("threat_monitor.degraded_scanning")

    assert found is not None
    assert found.source_component == "threat_monitor"


def test_get_missing_returns_none() -> None:
    registry = LimitationRegistry()
    assert registry.get("does.not.exist") is None


def test_clear_removes_limitation() -> None:
    registry = LimitationRegistry()
    registry.register(_descriptor())

    registry.clear("threat_monitor.degraded_scanning")

    assert registry.get("threat_monitor.degraded_scanning") is None


def test_list_filters_by_severity_and_source_component() -> None:
    registry = LimitationRegistry()
    registry.register(_descriptor("threat_monitor.degraded_scanning", "threat_monitor", LimitationSeverity.RESTRICTED))
    registry.register(
        _descriptor("sleep.recovery_required", "idle_cycle", LimitationSeverity.BLOCKING)
    )

    restricted = registry.list(severity=LimitationSeverity.RESTRICTED)
    from_sleep = registry.list(source_component="idle_cycle")

    assert [l.limitation_id for l in restricted] == ["threat_monitor.degraded_scanning"]
    assert [l.limitation_id for l in from_sleep] == ["sleep.recovery_required"]


def test_restricting_capability_finds_matches() -> None:
    registry = LimitationRegistry()
    registry.register(
        _descriptor(
            "muscular.locomotion_blocked",
            "muscular_system",
            LimitationSeverity.BLOCKING,
            related_capability_id="locomotion.walk",
        )
    )

    matches = registry.restricting_capability("locomotion.walk")

    assert len(matches) == 1
    assert matches[0].limitation_id == "muscular.locomotion_blocked"


def test_is_capability_blocked_only_true_for_blocking_severity() -> None:
    registry = LimitationRegistry()
    registry.register(
        _descriptor(
            "vision.advisory_only",
            "perception",
            LimitationSeverity.ADVISORY,
            related_capability_id="vision.object_detection",
        )
    )
    assert registry.is_capability_blocked("vision.object_detection") is False

    registry.register(
        _descriptor(
            "vision.blocked",
            "perception",
            LimitationSeverity.BLOCKING,
            related_capability_id="vision.object_detection",
        )
    )
    assert registry.is_capability_blocked("vision.object_detection") is True
