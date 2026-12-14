import unittest

from brain.action.action_system import ActionResult
from brain.action.agent_loop import AgentLoop
from brain.executive.types import Plan, Step


class Executive:
    async def deliberate(self, signal):
        return Plan(None, [Step("tool", {"name": "read", "args": {"path": "a"}})],
                    "read", 1.0)


class Prediction:
    async def predict(self, plan):
        return object()

    def should_proceed(self, prediction):
        return True


class Action:
    def __init__(self):
        self.calls = 0

    async def execute(self, plan):
        self.calls += 1
        return ActionResult(plan, "read result", True,
                            step_results=[{"type": "tool", "ok": True, "output": "read result"}])


class Memory:
    def add_turn(self, *args, **kwargs):
        pass


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_repeated_tool_is_not_executed_twice(self):
        action = Action()
        loop = AgentLoop(Executive(), action, Prediction(), Memory())
        result = await loop.run(object())
        self.assertEqual(action.calls, 1)
        self.assertTrue(result.blocked)
        self.assertIn("not confirmed complete", result.blocked_message)


if __name__ == "__main__":
    unittest.main()
