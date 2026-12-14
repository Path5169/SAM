"""Walks through the five example scenarios from the design brief.

Run with:
    python -m examples.example_scenarios
from the project root (after `pip install -e .` or with the project root
on PYTHONPATH).
"""

from self_model import (
    CapabilityDescriptor,
    LimitationDescriptor,
    LimitationSeverity,
    ComponentHealth,
    ComponentStatus,
    ResourceReading,
    SelfCore,
    StateSignal,
)


def _print_header(title: str) -> None:
    print(f"\n--- {title} ---")


def boot_application() -> SelfCore:
    core = SelfCore(application_name="SAM", version="0.1.0")
    core.on_initialize()
    core.on_activate()
    return core


def scenario_capability_query(core: SelfCore) -> None:
    _print_header("Scenario 1: Capability Query (Brain -> Self Model -> Capability Registry)")
    core.capabilities.register(
        CapabilityDescriptor("vision.object_detection", "perception", "Detect objects in visual input", "perception")
    )
    core.capabilities.register(
        CapabilityDescriptor("locomotion.walk", "muscular_system", "Bipedal locomotion", "action")
    )

    available = core.reflection.what_can_i_do()
    for capability in available:
        print(f"  - {capability.capability_id}: {capability.description} (owned by {capability.component_id})")


def scenario_limitation_query(core: SelfCore) -> None:
    _print_header("Scenario 2: Limitation Query (Brain -> Self Model -> Limitation Registry)")
    core.limitations.register(
        LimitationDescriptor(
            limitation_id="threat_monitor.degraded_scanning",
            description="Threat scanning is running at reduced capacity",
            source_component="threat_monitor",
            severity=LimitationSeverity.RESTRICTED,
        )
    )

    for limitation in core.reflection.what_cant_i_do():
        print(f"  - [{limitation.severity.value}] {limitation.description} (from {limitation.source_component})")


def scenario_component_health_snapshot(core: SelfCore) -> None:
    _print_header("Scenario 3: Component Health Snapshot (Component Awareness Manager -> Self Snapshot)")
    core.receive_component_health("threat_monitor", ComponentHealth.DEGRADED, reason="elevated scan load")
    core.receive_component_status("threat_monitor", ComponentStatus.ACTIVE)
    core.receive_component_health("io_gateway", ComponentHealth.HEALTHY)

    for component in core.reflection.what_components_do_i_have():
        if component.health.value != "unknown":
            print(f"  - {component.descriptor.display_name}: health={component.health.value}, status={component.status.value}")


def scenario_recovery_awareness(core: SelfCore) -> None:
    _print_header("Scenario 4: Recovery Awareness (Idle Cycle -> State Awareness Engine)")
    core.receive_state_signal(
        StateSignal(source_component="idle_cycle", dimension="activity", value="recovering", reason="rest cycle")
    )

    state = core.reflection.what_state_am_i_in()
    print(f"  activity={state.activity.value} (source={state.activity_source}), health={state.health.value}")


def scenario_full_self_reflection(core: SelfCore) -> None:
    _print_header("Scenario 5: Full Self Reflection (Self Reflection Interface -> Unified Self Report)")
    core.receive_resource_reading(
        ResourceReading("compute.cpu", "compute", capacity=100.0, used=42.0, unit="cores", source_component="resource_bus")
    )

    report = core.full_self_report()
    print(f"  identity: {report.identity.application_name} v{report.identity.version} (boot #{report.identity.boot_count})")
    print(f"  capabilities: {len(report.capabilities)}")
    print(f"  limitations: {len(report.limitations)}")
    print(f"  components tracked: {len(report.components)}")
    print(f"  state: activity={report.state.activity.value}, health={report.state.health.value}")
    print(f"  resources: {len(report.resources)}")

    diagnostics = core.run_diagnostics()
    print(f"  diagnostics: unhealthy={diagnostics.unhealthy_component_ids}, unexplained={diagnostics.unexplained_unhealthy_component_ids}")


def main() -> None:
    core = boot_application()
    scenario_capability_query(core)
    scenario_limitation_query(core)
    scenario_component_health_snapshot(core)
    scenario_recovery_awareness(core)
    scenario_full_self_reflection(core)


if __name__ == "__main__":
    main()
