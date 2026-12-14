"""Defensive security analysis and host posture inspection."""
from .analysis import (
    inspect_artifact, inspect_archive,
    analyze_artifact, analyze_repository,
    scan_with_clamav, scan_with_yara,
    audit_system,
    discover_tools,
    report_artifact,
)

# Core boundary-security runtime retained alongside the artifact-analysis facade.
from .core import SecurityCore

__all__ = [
    "inspect_artifact", "inspect_archive",
    "analyze_artifact", "analyze_repository",
    "scan_with_clamav", "scan_with_yara",
    "audit_system",
    "discover_tools",
    "report_artifact",
    "SecurityCore",
]

# Phase 4 safe computer autonomy
from .capability_broker import CapabilityBroker, CapabilityGrant, CapabilityDenied
from .sandbox_runtime import SafeProcessSandbox, SandboxResult, SandboxViolation
from .transactional_workspace import TransactionalWorkspace, WorkspaceTransaction
from .computer_control import SafeComputerController
