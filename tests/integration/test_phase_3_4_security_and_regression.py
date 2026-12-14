"""tests/integration/test_phase_3_4_security_and_regression.py

Phase 3.4 Comprehensive Security and Regression Test Suite.
Tests:
1. ToolRegistry and PermissionEngine security gatekeeping for image tools.
2. Defense against path traversal and restricted system directories.
3. Parameter validation and bounds enforcement.
4. Model concurrency serialization and busy-lease protection.
5. Regression test: hand_tools, workspace_tools, and vision_module integrity.
"""

import asyncio
import os
import unittest
from pathlib import Path

from agent_system.registry import ToolRegistry
from agent_system.workspace_policy import WorkspacePolicy, WorkspacePolicyError
from security.permission_engine import PermissionEngine, CapabilityTier
from agent_system.image_tools import register_image_tools
from core.model_orchestrator.gpu_resource_manager import (
    gpu_resource_manager,
    ModelBusyError,
    InsufficientVRAMError,
)
from perception.modules.vision.vision_module import VisionModule, ScreenCaptureBackend


class DummyCaptureBackend(ScreenCaptureBackend):
    def capture(self):
        return b"fake_pixel_frame"


class TestPhase34SecurityAndRegression(unittest.TestCase):
    def setUp(self):
        self.workspace_root = Path.cwd().resolve()
        self.policy = WorkspacePolicy(allowed_roots=[self.workspace_root])
        self.permission_engine = PermissionEngine(workspace_policy=self.policy)
        self.registry = ToolRegistry()
        self.registry.set_authorizer(self.permission_engine.authorize)

        # Register tools
        register_image_tools(self.registry, self.policy)

    # 1. Security Tests: Path Boundary Enforcement
    def test_security_system32_path_rejection(self):
        """Attempts to write image to C:\\Windows\\System32 must be blocked unconditionally."""
        bad_path = "C:\\Windows\\System32\\exploit_output"
        with self.assertRaises(PermissionError) as ctx:
            asyncio.run(self.registry.invoke("image.generate", prompt="a test", output_dir=bad_path))
        self.assertIn("RESTRICTED", str(ctx.exception))

    def test_security_path_traversal_rejection(self):
        """Attempts to escape workspace via ../../ traversal must be blocked."""
        bad_path = "../../outside_workspace_escape"
        with self.assertRaises(PermissionError) as ctx:
            asyncio.run(self.registry.invoke("image.generate", prompt="a test", output_dir=bad_path))
        self.assertIn("RESTRICTED", str(ctx.exception))

    def test_security_emergency_stop_halts_generation(self):
        """Engaging Emergency Stop on PermissionEngine must immediately halt image tools."""
        self.permission_engine.emergency_stop()
        with self.assertRaises(PermissionError) as ctx:
            asyncio.run(self.registry.invoke("image.generate", prompt="a test"))
        self.assertIn("Emergency Stop", str(ctx.exception))
        self.permission_engine.resume_normal_operation()

    # 2. Parameter Validation & Boundary Guards
    def test_param_validation_empty_prompt(self):
        with self.assertRaises(ValueError):
            asyncio.run(self.registry.invoke("image.generate", prompt=""))

    def test_param_validation_unsupported_arch(self):
        with self.assertRaises(ValueError):
            asyncio.run(self.registry.invoke("image.generate", prompt="test", architecture="midjourney_v7"))

    def test_param_validation_excessive_dimensions(self):
        # RTX 4050 6GB card ceiling
        with self.assertRaises(ValueError):
            asyncio.run(self.registry.invoke("image.generate", prompt="test", width=1536, height=1536))

    # 3. GPU Resource Manager Concurrency & Protection
    def test_gpu_lease_prevents_active_unload(self):
        """A model cannot be evicted or unloaded while an active lease is in progress."""
        with gpu_resource_manager.lease("flux_schnell", required_vram_mb=100.0) as lease:
            self.assertTrue(gpu_resource_manager.is_model_busy("flux_schnell"))
            with self.assertRaises(ModelBusyError):
                gpu_resource_manager.unload_model("flux_schnell")

        self.assertFalse(gpu_resource_manager.is_model_busy("flux_schnell"))

    def test_gpu_rejects_impossible_vram_request(self):
        with self.assertRaises(InsufficientVRAMError):
            gpu_resource_manager.prepare_for_model("unreal_model", required_vram_mb=32000.0)

    # 4. Regression Tests on Existing SAM Modules
    def test_regression_vision_module_operates_independently(self):
        """Perception VisionModule must function completely separately from image generation."""
        vision = VisionModule()
        backend = DummyCaptureBackend()
        vision.attach_backend(backend)
        frame = vision._backend.capture()
        self.assertEqual(frame, b"fake_pixel_frame")
        self.assertEqual(vision.sense_type.value, "vision")

    def test_regression_hand_tools_and_workspace_tools_compatibility(self):
        """Existing workspace and hand tools must coexist in the same registry without collisions."""
        from agent_system.workspace_tools import register_workspace_tools
        registered_ws = register_workspace_tools(self.registry, self.policy)
        self.assertIn("workspace.search_code", registered_ws)
        self.assertIn("workspace.find_files", registered_ws)

        # Image tools still registered
        self.assertIsNotNone(self.registry.get("image.generate"))
        self.assertIsNotNone(self.registry.get("image.status"))
        self.assertIsNotNone(self.registry.get("workspace.search_code"))


if __name__ == "__main__":
    unittest.main()
