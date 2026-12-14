import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from runtime.autonomy.jobs import BackgroundWork


class Chat:
    def __init__(self):
        self.calls = []

    async def handle_text(self, session_id, goal):
        self.calls.append((session_id, goal))
        return SimpleNamespace(text="Created a draft; user review required")


class Router:
    def __init__(self):
        self.events = []

    async def publish(self, event):
        self.events.append(event)


class BackgroundWorkTests(unittest.IsolatedAsyncioTestCase):
    async def test_goal_runs_once_and_result_survives_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            chat, router = Chat(), Router()
            work = BackgroundWork(chat, router, Path(directory))
            job = work.start("session", "Create a draft")
            await work.tasks[job["id"]]
            self.assertEqual(chat.calls, [("session", "Create a draft")])
            self.assertEqual(work.status(job["id"])["state"], "needs_review")
            reloaded = BackgroundWork(chat, router, Path(directory))
            self.assertEqual(reloaded.status(job["id"])["state"], "needs_review")
            self.assertEqual(len(router.events), 1)

    async def test_restart_does_not_replay_pending_action(self):
        with tempfile.TemporaryDirectory() as directory:
            chat = Chat()
            work = BackgroundWork(chat, Router(), Path(directory))
            job = work.start("session", "Create a draft")
            await work.cancel(job["id"])
            self.assertNotEqual(work.status(job["id"])["state"], "running")
            self.assertEqual(chat.calls, [])


if __name__ == "__main__":
    unittest.main()
