"""Behavioral checks for local desktop awareness and control."""
import asyncio
import json
import unittest
from unittest.mock import patch

from runtime.awareness.service import ScreenAwareness, _local_vision
from runtime.chat.runtime import _screen_request
from runtime.chat.runtime import ChatRuntime
from runtime.events.router import EventRouter
from runtime.session.manager import SessionManager


class Router:
    def __init__(self):
        self.events = []

    async def publish(self, event):
        self.events.append(event)


class ScreenAwarenessTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_never_captures(self):
        frames = []
        service = ScreenAwareness(Router(), capture=lambda *args: frames.append(args),
                                  window=lambda: "Editor", model="local-vision")
        answer = await service.describe("What is on my screen?")
        self.assertIn("off", answer)
        self.assertEqual(frames, [])

    async def test_window_monitor_and_shutdown(self):
        router = Router()
        service = ScreenAwareness(router, window=lambda: "Editor", model="")
        await service.set_enabled(True)
        for _ in range(20):
            if len(router.events) >= 1:
                break
            await asyncio.sleep(0.02)
        self.assertEqual(service.status()["window"], "Editor")
        self.assertEqual(len(router.events), 1)
        await service.stop()
        self.assertFalse(service.enabled)

    async def test_missing_model_does_not_capture(self):
        frames = []
        service = ScreenAwareness(Router(), capture=lambda *args: frames.append(args),
                                  window=lambda: "Editor", model="")
        await service.set_enabled(True)
        answer = await service.describe("Read my screen")
        self.assertIn("SAM_VISION_MODEL", answer)
        self.assertEqual(frames, [])
        await service.stop()

    def test_screen_intent_is_explicit(self):
        self.assertTrue(_screen_request("What is on my screen?"))
        self.assertFalse(_screen_request("Build a screen recorder"))

    def test_vision_endpoint_rejects_remote_address_before_network(self):
        with self.assertRaises(ValueError):
            _local_vision("frame", "describe", "model", "https://example.com")

    async def test_screen_question_reaches_awareness_without_brain(self):
        sessions = SessionManager()
        session = sessions.create()
        chat = ChatRuntime(object(), sessions, EventRouter())
        service = ScreenAwareness(chat._router, window=lambda: "Editor", model="")
        chat.screen_awareness = service
        answer = await chat.handle_text(session.id, "What is on my screen?")
        self.assertIn("off", answer.text)


if __name__ == "__main__":
    unittest.main()
