import unittest

from brain.action.action_system import ActionResult
from brain.action.agent_loop import AgentLoop
from brain.executive.types import Plan, Step


class Executive:
    def __init__(self):
        self.calls = 0

    async def deliberate(self, signal):
        self.calls += 1
        if self.calls == 1:
            return Plan(None, [Step("tool", {"name": "lookup", "args": {"query": "SAM"}})],
                        "lookup first", 1.0)
        return Plan(None, [Step("respond", {"content": "I used the lookup result."})],
                    "respond from observation", 1.0)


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
        if any(step.type == "tool" for step in plan.steps):
            return ActionResult(plan, "real lookup result", True,
                                step_results=[{"type": "tool", "ok": True, "output": "real lookup result"}])
        return ActionResult(plan, "I used the lookup result.", True,
                            step_results=[{"type": "respond", "ok": True, "output": "I used the lookup result."}])


class Memory:
    def __init__(self):
        self.turns = []

    def add_turn(self, *args, **kwargs):
        self.turns.append((args, kwargs))


class AgentLoopObservationTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_result_is_observed_before_final_response(self):
        executive = Executive()
        action = Action()
        memory = Memory()
        loop = AgentLoop(executive, action, Prediction(), memory)

        result = await loop.run(object())

        self.assertEqual(executive.calls, 2)
        self.assertEqual(action.calls, 2)
        self.assertFalse(result.blocked)
        self.assertEqual(result.action_result.output, "I used the lookup result.")
        self.assertTrue(memory.turns)
        self.assertEqual(memory.turns[0][0][0], "tool")
        self.assertIn("real lookup result", memory.turns[0][0][1])


if __name__ == "__main__":
    unittest.main()
