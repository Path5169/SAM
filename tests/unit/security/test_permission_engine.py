"""Tests for security.permission_engine: 4 capability tiers, emergency stop, and command safeguards."""
from __future__ import annotations

import tempfile
from pathlib import Path
import pytest
from unittest.mock import MagicMock

from security.permission_engine import CapabilityTier, PermissionEngine
from agent_system.execution_policy import ApprovalRequired
from agent_system.workspace_policy import WorkspacePolicy


@pytest.fixture
def temp_workspace():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp).resolve()


class TestPermissionEngine:
    def test_routine_execution_authorized_autonomously(self, temp_workspace):
        policy = WorkspacePolicy(allowed_roots=[temp_workspace])
        engine = PermissionEngine(workspace_policy=policy)

        mock_spec = MagicMock()
        mock_spec.name = "hand.read_file"
        mock_spec.risk_tier = "read_only"

        # Should pass without raising
        engine.authorize(mock_spec, {"path": str(temp_workspace / "test.txt")})

    def test_productive_execution_inside_workspace(self, temp_workspace):
        policy = WorkspacePolicy(allowed_roots=[temp_workspace])
        engine = PermissionEngine(workspace_policy=policy)

        mock_spec = MagicMock()
        mock_spec.name = "hand.write_file"
        mock_spec.risk_tier = "reversible"

        # Safe workspace file write passes autonomously
        engine.authorize(mock_spec, {"path": str(temp_workspace / "code.py"), "content": "print(1)"})

    def test_consequential_requires_approval(self, temp_workspace):
        policy = WorkspacePolicy(allowed_roots=[temp_workspace])
        engine = PermissionEngine(workspace_policy=policy)

        mock_spec = MagicMock()
        mock_spec.name = "hand.execute_command"
        mock_spec.risk_tier = "system_control"

        with pytest.raises(ApprovalRequired):
            engine.authorize(mock_spec, {"command": "npm install"})

        # Granting approval should allow execution
        engine.grant_task_approval("hand.execute_command")
        engine.authorize(mock_spec, {"command": "npm install"})

    def test_restricted_dangerous_command_blocked(self, temp_workspace):
        policy = WorkspacePolicy(allowed_roots=[temp_workspace])
        engine = PermissionEngine(workspace_policy=policy)

        mock_spec = MagicMock()
        mock_spec.name = "hand.execute_command"
        mock_spec.risk_tier = "system_control"

        # format C: is dangerous and must be blocked as RESTRICTED
        with pytest.raises(PermissionError, match="RESTRICTED"):
            engine.authorize(mock_spec, {"command": "format c: /q"})

    def test_restricted_sensitive_path_blocked(self, temp_workspace):
        policy = WorkspacePolicy(allowed_roots=[temp_workspace])
        engine = PermissionEngine(workspace_policy=policy)

        mock_spec = MagicMock()
        mock_spec.name = "hand.read_file"
        mock_spec.risk_tier = "read_only"

        # Reading an SSH key or credential path is blocked
        with pytest.raises(PermissionError, match="RESTRICTED"):
            engine.authorize(mock_spec, {"path": "~/.ssh/id_rsa"})

    def test_emergency_stop_blocks_all_execution(self, temp_workspace):
        policy = WorkspacePolicy(allowed_roots=[temp_workspace])
        engine = PermissionEngine(workspace_policy=policy)

        mock_spec = MagicMock()
        mock_spec.name = "hand.read_file"
        mock_spec.risk_tier = "read_only"

        engine.emergency_stop()
        with pytest.raises(PermissionError, match="Emergency Stop"):
            engine.authorize(mock_spec, {"path": str(temp_workspace / "test.txt")})

        engine.resume_normal_operation()
        engine.authorize(mock_spec, {"path": str(temp_workspace / "test.txt")})
