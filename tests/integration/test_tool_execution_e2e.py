"""tests/integration/test_tool_execution_e2e.py

Tests real end-to-end tool execution through SAM's ToolRegistry and PermissionEngine.
"""

import asyncio
import unittest
from pathlib import Path
from PIL import Image

from agent_system.registry import ToolRegistry
from agent_system.workspace_policy import WorkspacePolicy
from security.permission_engine import PermissionEngine
from agent_system.image_tools import register_image_tools


class TestToolExecutionE2E(unittest.TestCase):
    def setUp(self):
        self.workspace_root = Path.cwd().resolve()
        self.policy = WorkspacePolicy(allowed_roots=[self.workspace_root])
        self.permission_engine = PermissionEngine(workspace_policy=self.policy)
        self.registry = ToolRegistry()
        self.registry.set_authorizer(self.permission_engine.authorize)
        register_image_tools(self.registry, self.policy)

    def test_e2e_tool_generation(self):
        print("\n[*] Invoking 'image.generate' via ToolRegistry.invoke()...")
        prompt = "a solitary wooden rowboat anchored on calm turquoise water, morning mist, 35mm film photograph"
        result = asyncio.run(
            self.registry.invoke(
                "image.generate",
                prompt=prompt,
                architecture="sd15_lora",
                steps=10,
                width=512,
                height=512,
                seed=555,
                photorealism_mode=True,
            )
        )
        print(f"    Returned result: {result}")
        self.assertEqual(result["status"], "success")
        self.assertIn("image_path", result)

        out_file = Path(result["image_path"])
        self.assertTrue(out_file.exists())
        self.assertGreater(out_file.stat().st_size, 0)

        with Image.open(str(out_file)) as img:
            img.verify()
            self.assertEqual(img.format, "PNG")
        print("    File verified and opened cleanly with PIL!")


if __name__ == "__main__":
    unittest.main()
