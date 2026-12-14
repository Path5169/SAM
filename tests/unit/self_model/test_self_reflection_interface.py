from self_model import ActivityState, CapabilityDescriptor, LimitationDescriptor, ComponentHealth, SelfCore


def test_who_am_i_returns_identity(self_core: SelfCore) -> None:
    identity = self_core.reflection.who_am_i()
    assert identity.application_name == "SAM"
    assert identity.boot_count == 1


def test_what_can_i_do_defaults_to_enabled_only(self_core: SelfCore) -> None:
    self_core.capabilities.register(
        CapabilityDescriptor("vision.object_detection", "perception", "Detect objects", "perception")
    )
    self_core.capabilities.register(
        CapabilityDescriptor("locomotion.walk", "muscular_system", "Walk", "action", enabled=False)
    )

    enabled = self_core.reflection.what_can_i_do()
    everything = self_core.reflection.what_can_i_do(enabled_only=False)

    assert [c.capability_id for c in enabled] == ["vision.object_detection"]
    assert len(everything) == 2


def test_what_cant_i_do_lists_limitations(self_core: SelfCore) -> None:
    self_core.limitations.register(
        LimitationDescriptor("sleep.recovery_required", "Recovery in progress", "idle_cycle")
    )

    limitations = self_core.reflection.what_cant_i_do()

    assert len(limitations) == 1
    assert limitations[0].source_component == "idle_cycle"


def test_what_components_do_i_have_includes_seeded_roster(self_core: SelfCore) -> None:
    components = self_core.reflection.what_components_do_i_have()
    assert len(components) == 18


def test_what_state_am_i_in_reflects_activation(self_core: SelfCore) -> None:
    snapshot = self_core.reflection.what_state_am_i_in()
    assert snapshot.activity == ActivityState.AWAKE


def test_full_self_report_aggregates_every_dimension(self_core: SelfCore) -> None:
    self_core.components.update_health("threat_monitor", ComponentHealth.HEALTHY)

    report = self_core.reflection.full_self_report()

    assert report.identity.application_name == "SAM"
    assert len(report.components) == 18
    assert report.state.activity == ActivityState.AWAKE
    assert report.capabilities == []
    assert report.limitations == []
    assert report.resources == []
