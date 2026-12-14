"""Structured reporting for defensive security analysis."""
from dataclasses import asdict
from pathlib import Path

from .sandbox_policy import SandboxPolicy
from .static_analysis import analyze_artifact, analyze_repository


def report_artifact(path, *, sandbox_policy: SandboxPolicy | None = None):
    """Return a serialisable defensive report plus the policy for any future
    isolated dynamic-analysis stage.

    The current static analysis never executes the target.  The policy is
    recorded explicitly so a future sandbox runner cannot silently inherit
    host network, write, or process-creation privileges.
    """
    policy = sandbox_policy or SandboxPolicy()
    result = analyze_repository(path) if Path(path).is_dir() else analyze_artifact(path)
    return {
        "target": result.target,
        "findings": [asdict(item) for item in result.findings],
        "files": result.files,
        "sandbox_policy": {
            "network": policy.network,
            "filesystem_write": policy.filesystem_write,
            "process_creation": policy.process_creation,
        },
    }
