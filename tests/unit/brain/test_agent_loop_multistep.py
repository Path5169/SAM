import unittest

from brain.action.action_system import ActionResult
from brain.action.agent_loop import AgentLoop
from brain.executive.types import Plan, Step


class Executive:
    def __init__(self):
        self.calls = 0
        self.observations = []

    async def deliberate(self, signal):
        self.calls += 1
        steps = [
            Step("tool", {"name": "create_dir", "args": {"path": "Desktop/Napoleon"}}),
            Step("tool", {"name": "create_file", "args": {"path": "Desktop/Napoleon/history.txt"}}),
            Step("tool", {"name": "write_file", "args": {"path": "Desktop/Napoleon/history.txt", "content": "Napoleon history"}}),
            Step("tool", {"name": "read_file", "args": {"path": "Desktop/Napoleon/history.txt"}}),
        ]
        if self.calls <= len(steps):
            return Plan(None, [steps[self.calls - 1]], f"step {self.calls}", 1.0)
        return Plan(None, [Step("respond", {"content": "Done and verified."})], "verified", 1.0)


class Prediction:
    async def predict(self, plan):
        return object()

    def should_proceed(self, prediction):
        return True


class Action:
    def __init__(self):
        self.calls = []

    async def execute(self, plan):
        self.calls.append(plan.steps[0].payload["name"] if plan.steps[0].type == "tool" else "respond")
        name = self.calls[-1]
        output = {
            "create_dir": "created folder",
            "create_file": "created file",
            "write_file": "wrote 17 chars",
            "read_file": "Napoleon history",
            "respond": "Done and verified.",
        }[name]
        return ActionResult(plan, output, True, step_results=[{"type": plan.steps[0].type, "ok": True, "output": output}])


class Memory:
    def __init__(self):
        self.turns = []

    def add_turn(self, *args, **kwargs):
        self.turns.append((args, kwargs))


class AgentLoopMultiStepTests(unittest.IsolatedAsyncioTestCase):
    async def test_multi_step_goal_runs_until_final_response(self):
        executive = Executive()
        action = Action()
        memory = Memory()
        loop = AgentLoop(executive, action, Prediction(), memory, max_iterations=8)

        result = await loop.run(object())

        self.assertFalse(result.blocked)
        self.assertEqual(action.calls, ["create_dir", "create_file", "write_file", "read_file", "respond"])
        self.assertEqual(executive.calls, 5)
        self.assertEqual(result.action_result.output, "Done and verified.")
        self.assertEqual(sum(1 for args, _ in memory.turns if args[0] == "tool"), 4)


if __name__ == "__main__":
    unittest.main()
