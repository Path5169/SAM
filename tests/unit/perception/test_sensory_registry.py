from __future__ import annotations

import unittest

from perception.core.perception_registry import (
    PerceptionRegistry, DuplicateModuleError, ModuleNotFoundError,
)
from perception.modules.vision.vision_module import VisionModule


class TestSensoryRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = PerceptionRegistry()

    def test_register_and_get(self) -> None:
        module = VisionModule()
        self.registry.register(module)
        self.assertIs(self.registry.get("vision"), module)

    def test_duplicate_registration_raises(self) -> None:
        self.registry.register(VisionModule())
        with self.assertRaises(DuplicateModuleError):
            self.registry.register(VisionModule())

    def test_deregister_removes_module(self) -> None:
        self.registry.register(VisionModule())
        self.registry.deregister("vision")
        self.assertFalse(self.registry.has("vision"))

    def test_get_missing_module_raises(self) -> None:
        with self.assertRaises(ModuleNotFoundError):
            self.registry.get("nonexistent")

    def test_disable_excludes_from_enabled_list(self) -> None:
        self.registry.register(VisionModule())
        self.registry.disable("vision")
        self.assertEqual(self.registry.all_enabled(), [])
        self.assertEqual(len(self.registry.all_modules()), 1)


if __name__ == "__main__":
    unittest.main()
