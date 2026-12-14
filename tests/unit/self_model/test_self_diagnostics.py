from self_model import LimitationDescriptor, ComponentHealth, SelfCore


def test_run_with_no_issues_reports_empty_flags(self_core: SelfCore) -> None:
    report = self_core.run_diagnostics()

    assert report.unhealthy_component_ids == []
    assert report.stale_component_ids == []
    assert report.unexplained_unhealthy_component_ids == []
    assert report.component_count == 18


def test_unhealthy_component_without_limitation_is_unexplained(self_core: SelfCore) -> None:
    self_core.components.update_health("threat_monitor", ComponentHealth.IMPAIRED)

    report = self_core.run_diagnostics()

    assert "threat_monitor" in report.unhealthy_component_ids
    assert "threat_monitor" in report.unexplained_unhealthy_component_ids


def test_unhealthy_component_with_matching_limitation_is_explained(self_core: SelfCore) -> None:
    self_core.components.update_health("threat_monitor", ComponentHealth.IMPAIRED)
    self_core.limitations.register(
        LimitationDescriptor("threat_monitor.degraded_scanning", "Reduced scanning capacity", "threat_monitor")
    )

    report = self_core.run_diagnostics()

    assert "threat_monitor" in report.unhealthy_component_ids
    assert "threat_monitor" not in report.unexplained_unhealthy_component_ids


def test_identity_report_contains_application_name(self_core: SelfCore) -> None:
    text = self_core.diagnostics.identity_report()
    assert "SAM" in text
    assert "boot_count=1" in text


def test_component_map_contains_health_and_status_for_every_component(self_core: SelfCore) -> None:
    component_map = self_core.diagnostics.component_map()

    assert "self_model" in component_map
    assert component_map["self_model"]["status"] == "active"
    assert component_map["self_model"]["health"] == "healthy"
    assert len(component_map) == 18
