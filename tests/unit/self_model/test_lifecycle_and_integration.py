from self_model import (
    ActivityState,
    CapabilityDescriptor,
    LifecyclePhase,
    LimitationDescriptor,
    LimitationSeverity,
    ComponentHealth,
    ComponentStatus,
    ResourceReading,
    SelfCore,
    StateSignal,
)



# Lifecycle participation


def test_fresh_core_starts_uninitialized() -> None:
    core = SelfCore(application_name="SAM")
    assert core.phase == LifecyclePhase.UNINITIALIZED
    assert core.components.get_component(SelfCore.SELF_COMPONENT_ID).status == ComponentStatus.INITIALIZING


def test_initialize_then_activate_reaches_active_and_awake() -> None:
    core = SelfCore(application_name="SAM")
    core.on_initialize()
    assert core.phase == LifecyclePhase.INITIALIZING
    assert core.identity.get_identity().boot_count == 1

    core.on_activate()
    assert core.phase == LifecyclePhase.ACTIVE
    assert core.components.get_component(SelfCore.SELF_COMPONENT_ID).status == ComponentStatus.ACTIVE
    assert core.state.get_current_state().activity == ActivityState.AWAKE


def test_suspend_and_resume_round_trip(self_core: SelfCore) -> None:
    self_core.on_suspend(reason="entering sleep cycle")
    assert self_core.phase == LifecyclePhase.SUSPENDED
    assert self_core.state.get_current_state().activity == ActivityState.RESTRICTED

    self_core.on_resume()
    assert self_core.phase == LifecyclePhase.ACTIVE
    assert self_core.state.get_current_state().activity == ActivityState.AWAKE


def test_shutdown_reaches_terminated(self_core: SelfCore) -> None:
    self_core.on_shutdown(reason="planned maintenance")

    assert self_core.phase == LifecyclePhase.TERMINATED
    assert self_core.components.get_component(SelfCore.SELF_COMPONENT_ID).status == ComponentStatus.DISABLED
    assert self_core.state.get_current_state().activity == ActivityState.SHUTTING_DOWN


def test_a_second_boot_increments_boot_count() -> None:
    core = SelfCore(application_name="SAM")
    core.on_initialize()
    core.on_shutdown(reason="restart")
    core.on_initialize()

    assert core.identity.get_identity().boot_count == 2



# Scenario 1: Capability Query
# Brain -> Self Model -> Capability Registry -> Available Capabilities Returned


def test_scenario_capability_query(self_core: SelfCore) -> None:
    self_core.capabilities.register(
        CapabilityDescriptor("vision.object_detection", "perception", "Detect objects", "perception")
    )
    self_core.capabilities.register(
        CapabilityDescriptor("locomotion.walk", "muscular_system", "Bipedal locomotion", "action")
    )

    available = self_core.reflection.what_can_i_do()

    assert {c.capability_id for c in available} == {"vision.object_detection", "locomotion.walk"}



# Scenario 2: Limitation Query
# Brain -> Self Model -> Limitation Registry -> Restrictions Returned


def test_scenario_limitation_query(self_core: SelfCore) -> None:
    self_core.limitations.register(
        LimitationDescriptor(
            "threat_monitor.degraded_scanning",
            "Threat scanning running at reduced capacity",
            "threat_monitor",
            severity=LimitationSeverity.RESTRICTED,
        )
    )

    restrictions = self_core.reflection.what_cant_i_do()

    assert len(restrictions) == 1
    assert restrictions[0].severity == LimitationSeverity.RESTRICTED



# Scenario 3: Component Health Snapshot
# Component Awareness Manager -> Current Component States -> Self Snapshot Generated


def test_scenario_component_health_snapshot(self_core: SelfCore) -> None:
    self_core.receive_component_health("threat_monitor", ComponentHealth.DEGRADED, reason="elevated load")
    self_core.receive_component_status("threat_monitor", ComponentStatus.ACTIVE)

    snapshot = self_core.full_self_report()
    threat_monitor_component = next(r for r in snapshot.components if r.descriptor.component_id == "threat_monitor")

    assert threat_monitor_component.health == ComponentHealth.DEGRADED
    assert threat_monitor_component.status == ComponentStatus.ACTIVE
    assert threat_monitor_component.last_reason == "elevated load"



# Scenario 4: Recovery Awareness
# Idle Cycle -> Recovery State -> State Awareness Engine -> Self Updated


def test_scenario_recovery_awareness(self_core: SelfCore) -> None:
    self_core.receive_state_signal(
        StateSignal(source_component="idle_cycle", dimension="activity", value="recovering", reason="rest cycle")
    )

    state = self_core.reflection.what_state_am_i_in()

    assert state.activity == ActivityState.RECOVERING
    assert state.activity_source == "idle_cycle"



# Scenario 5: Full Self Reflection
# Self Reflection Interface -> Identity/Capabilities/Limitations/Resources/
# States/Components -> Unified Self Report


def test_scenario_full_self_reflection(self_core: SelfCore) -> None:
    self_core.capabilities.register(
        CapabilityDescriptor("vision.object_detection", "perception", "Detect objects", "perception")
    )
    self_core.limitations.register(
        LimitationDescriptor("sleep.recovery_required", "Recovery in progress", "idle_cycle")
    )
    self_core.receive_resource_reading(
        ResourceReading("compute.cpu", "compute", capacity=100.0, used=40.0, unit="cores", source_component="resource_bus")
    )
    self_core.receive_state_signal(
        StateSignal(source_component="idle_cycle", dimension="activity", value="recovering")
    )

    report = self_core.full_self_report()

    assert report.identity.application_name == "SAM"
    assert len(report.capabilities) == 1
    assert len(report.limitations) == 1
    assert len(report.components) == 18
    assert report.state.activity == ActivityState.RECOVERING
    assert len(report.resources) == 1
