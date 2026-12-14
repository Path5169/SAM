import asyncio
import base64
import io
import re
import unittest
from unittest.mock import patch

from PIL import Image
from runtime.awareness.service import ScreenAwareness


def frame(color):
    out = io.BytesIO()
    Image.new("RGB", (200, 100), color).save(out, format="JPEG")
    return {"frame": base64.b64encode(out.getvalue()).decode(),
            "width": 200, "height": 100, "desktop_width": 400,
            "desktop_height": 200, "left": 20, "top": 30}


class Router:
    def __init__(self): self.events = []
    async def publish(self, event): self.events.append(event)


class Registry:
    def __init__(self): self.calls = []
    def get(self, name): return object() if name == "hand.click" else None
    async def invoke(self, name, **kwargs):
        self.calls.append((name, kwargs))
        return "Click dispatched"


class VisualClickTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.registry = Registry()
        self.router = Router()
        self.screen = frame("white")
        self.window_name = "Editor"
        self.service = ScreenAwareness(self.router, capture_sized=lambda *_: self.screen,
                window=lambda: self.window_name, window_handle=lambda: 17,
                model="local-vision")
        self.service.registry = self.registry
        await self.service.set_enabled(True)

    async def asyncTearDown(self):
        await self.service.stop()

    async def test_propose_confirm_scales_coordinates_and_checks_result(self):
        with patch("runtime.awareness.service.is_available", return_value=True), patch(
            "runtime.awareness.service._local_vision",
            return_value='{"x": 50, "y": 25, "confidence": 0.9, "label": "Open"}'):
            proposal = await self.service.propose_click("local", "Open")
        self.assertIn("No action has been taken", proposal)
        self.assertEqual(self.registry.calls, [])
        self.assertEqual(self.router.events[-1].payload["state"], "target_proposed")
        token = re.search(r"/screen confirm ([0-9a-f]{8})", proposal).group(1)
        result = await self.service.confirm_click("local", token)
        self.assertIn("outcome is unverified", result)
        self.assertEqual(self.registry.calls, [("hand.click", {"x": 120, "y": 80})])
        self.assertIn("not found", await self.service.confirm_click("local", token))

    async def test_changed_screen_cancels_before_click(self):
        with patch("runtime.awareness.service.is_available", return_value=True), patch(
            "runtime.awareness.service._local_vision",
            return_value='{"x": 50, "y": 25, "confidence": 0.9, "label": "Open"}'):
            proposal = await self.service.propose_click("local", "Open")
        self.screen = frame("black")
        token = re.search(r"/screen confirm ([0-9a-f]{8})", proposal).group(1)
        self.assertIn("cancelled", await self.service.confirm_click("local", token))
        self.assertEqual(self.registry.calls, [])

    async def test_ambiguous_target_never_proposes_click(self):
        with patch("runtime.awareness.service.is_available", return_value=True), patch(
            "runtime.awareness.service._local_vision",
            return_value='{"x": 50, "y": 25, "confidence": 0.3, "label": "Open"}'):
            result = await self.service.propose_click("local", "Open")
        self.assertIn("No click was made", result)
        self.assertEqual(self.registry.calls, [])


if __name__ == "__main__": unittest.main()
