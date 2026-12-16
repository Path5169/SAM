"""tests/unit/core/model_orchestrator/test_gpu_resource_manager.py

Unit tests for central GPUResourceManager:
- Singleton integrity
- Lease acquisition & release
- Protection against unloading busy leased models
- Automatic eviction of idle models
- Insufficient VRAM error handling
"""

import unittest
from core.model_orchestrator.gpu_resource_manager import (
    GPUResourceManager,
    ModelBusyError,
    InsufficientVRAMError,
    GPULease,
)


class TestGPUResourceManager(unittest.TestCase):
    def setUp(self):
        self.mgr = GPUResourceManager()
        # Reset state for testing
        self.mgr._resident_models.clear()
        self.mgr._unloaders.clear()
        self.mgr._active_leases.clear()

    def test_singleton(self):
        mgr2 = GPUResourceManager()
        self.assertIs(self.mgr, mgr2)

    def test_lease_lifecycle(self):
        with self.mgr.lease("test_model", required_vram_mb=1000.0) as lease:
            self.assertIsInstance(lease, GPULease)
            self.assertTrue(lease.active)
            self.assertEqual(lease.model_id, "test_model")
            self.assertTrue(self.mgr.is_model_busy("test_model"))

            # Invariant: Cannot unload a model while actively leased
            with self.assertRaises(ModelBusyError):
                self.mgr.unload_model("test_model")

        # After context exit, lease should be released
        self.assertFalse(self.mgr.is_model_busy("test_model"))

    def test_unloader_registration_and_execution(self):
        unloaded = False

        def mock_unloader():
            nonlocal unloaded
            unloaded = True

        self.mgr.register_unloader("mock_sd", mock_unloader)
        self.mgr.mark_resident("mock_sd", estimated_vram_mb=2500.0)
        self.assertIn("mock_sd", self.mgr._resident_models)

        # Unload idle model
        self.mgr.unload_model("mock_sd")
        self.assertTrue(unloaded)
        self.assertNotIn("mock_sd", self.mgr._resident_models)

    def test_insufficient_vram_handling(self):
        # Trying to allocate more than total hardware ceiling (e.g. 15,000 MB on 6GB card)
        with self.assertRaises(InsufficientVRAMError) as ctx:
            self.mgr.prepare_for_model("huge_model", required_vram_mb=15000.0)

        err = ctx.exception
        self.assertEqual(err.requested_mb, 15000.0)
        self.assertIn("huge_model", str(err) or "")

    def test_get_status_structure(self):
        status = self.mgr.get_status()
        self.assertIn("gpu_hardware", status)
        self.assertIn("resident_models", status)
        self.assertIn("active_leases", status)
        self.assertIn("is_busy", status)
        self.assertFalse(status["is_busy"])


if __name__ == "__main__":
    unittest.main()
