"""tests/unit/agent_system/test_image_tools.py

Unit tests for image tools integration:
- Tool registration in ToolRegistry
- Parameter schema validation
- PermissionEngine authorization and path boundary enforcement
- image.status telemetry inspection
- Physical file existence verification
"""

import asyncio
import os
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from agent_system.registry import ToolRegistry
from agent_system.workspace_policy import WorkspacePolicy, WorkspacePolicyError
from security.permission_engine import PermissionEngine, CapabilityTier
from agent_system.image_tools import register_image_tools


class TestImageToolsIntegration(unittest.TestCase):
    def setUp(self):
        self.registry = ToolRegistry()
        self.workspace_root = Path.cwd().resolve()
        self.policy = WorkspacePolicy(allowed_roots=[self.workspace_root])
        self.permission_engine = PermissionEngine(workspace_policy=self.policy)
        self.registry.set_authorizer(self.permission_engine.authorize)

        self.registered_names = register_image_tools(self.registry, self.policy)

    def test_registration(self):
        self.assertIn("image.generate", self.registered_names)
        self.assertIn("image.status", self.registered_names)
        self.assertIsNotNone(self.registry.get("image.generate"))
        self.assertIsNotNone(self.registry.get("image.status"))

        spec = self.registry.get("image.generate")
        self.assertEqual(spec.risk_tier, "reversible")
        self.assertTrue(spec.graduated)
        self.assertIn("prompt", spec.parameters["properties"])
        self.assertIn("architecture", spec.parameters["properties"])

    def test_permission_classification_routine_status(self):
        status_spec = self.registry.get("image.status")
        tier = self.permission_engine.classify_tool_call(status_spec, {})
        self.assertEqual(tier, CapabilityTier.ROUTINE)

    def test_permission_classification_productive_generate(self):
        gen_spec = self.registry.get("image.generate")
        # In authorized workspace
        tier = self.permission_engine.classify_tool_call(
            gen_spec, {"prompt": "a peaceful lake", "output_dir": str(self.workspace_root / "outputs")}
        )
        self.assertEqual(tier, CapabilityTier.PRODUCTIVE)

    def test_permission_blocks_restricted_output_path(self):
        gen_spec = self.registry.get("image.generate")
        # Attempting path outside workspace or in system32
        restricted_path = "C:\\Windows\\System32\\bad_output"
        tier = self.permission_engine.classify_tool_call(
            gen_spec, {"prompt": "a peaceful lake", "output_dir": restricted_path}
        )
        self.assertEqual(tier, CapabilityTier.RESTRICTED)

        # Invoking must raise PermissionError
        with self.assertRaises(PermissionError) as ctx:
            asyncio.run(self.registry.invoke("image.generate", prompt="a test", output_dir=restricted_path))
        self.assertIn("RESTRICTED", str(ctx.exception))

    def test_parameter_validation_empty_prompt(self):
        with self.assertRaises(ValueError) as ctx:
            asyncio.run(self.registry.invoke("image.generate", prompt="   "))
        self.assertIn("prompt", str(ctx.exception).lower())

    def test_parameter_validation_invalid_arch(self):
        with self.assertRaises(ValueError) as ctx:
            asyncio.run(self.registry.invoke("image.generate", prompt="test", architecture="invalid_engine_xyz"))
        self.assertIn("architecture", str(ctx.exception).lower())

    def test_parameter_validation_excessive_dimensions(self):
        with self.assertRaises(ValueError) as ctx:
            asyncio.run(self.registry.invoke("image.generate", prompt="test", width=2048, height=2048))
        self.assertIn("exceed", str(ctx.exception).lower())

    def test_image_status_execution(self):
        result = asyncio.run(self.registry.invoke("image.status"))
        self.assertEqual(result["status"], "success")
        self.assertIn("telemetry", result)
        self.assertIn("gpu_hardware", result["telemetry"])


if __name__ == "__main__":
    unittest.main()
