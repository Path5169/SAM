"""Long-task reliability: the model must SEE tool results, recover from
failures, verify, and never be reported as done when it isn't."""
import unittest

from brain.action.action_system import ActionResult
from brain.action.agent_loop import AgentLoop
from brain.executive.turn_context import progress_snapshot, reset_progress_callback, set_progress_callback
from brain.executive.types import Plan, Step


class Percept:  content = "make 12 files then verify"
class Signal:   percept = Percept()


def tool(name, **args):
    return Plan(None, [Step("tool", {"name": name, "args": args})], f"tool_call:{name}", 1.0)


def say(text):
    return Plan(None, [Step("respond", {"content": text})], "direct_response", 1.0)


class ScriptedExecutive:
    """Returns scripted plans and records what the model would have seen."""
    def __init__(self, plans):
        self.plans, self.seen = list(plans), []

    async def deliberate(self, signal):
        self.seen.append(progress_snapshot())
        return self.plans.pop(0)


class Pred:
    async def predict(self, plan): return object()
    def should_proceed(self, p): return True


class Mem:
    def add_turn(self, *a, **k): pass


class FakeAction:
    def __init__(self, fail_first=()):
        self.fail_first, self.calls = set(fail_first), []

    async def execute(self, plan):
        step = plan.steps[0]
        if step.type != "tool":
            return ActionResult(plan, step.payload["content"], True,
                                step_results=[{"type": step.type, "output": step.payload["content"], "ok": True}])
        key = (step.payload["name"], str(step.payload["args"]))
        self.calls.append(key)
        if key in self.fail_first:
            self.fail_first.discard(key)
            return ActionResult(plan, "Action failed: boom", False, "boom",
                                step_results=[{"type": "tool", "error": "boom", "ok": False}])
        return ActionResult(plan, "ok", True,
                            step_results=[{"type": "tool", "output": "ok", "ok": True}])


class LongTaskTests(unittest.IsolatedAsyncioTestCase):
    async def test_emits_safe_live_progress_events(self):
        events = []
        token = set_progress_callback(events.append)
        try:
            ex = ScriptedExecutive([tool("create_file", path="secret.txt"), say("done")])
            res = await AgentLoop(ex, FakeAction(), Pred(), Mem()).run(Signal())
        finally:
            reset_progress_callback(token)
        self.assertFalse(res.blocked)
        kinds = [event["type"] for event in events]
        self.assertEqual(kinds[0], "task_started")
        self.assertIn("task_step_started", kinds)
        self.assertIn("task_step_completed", kinds)
        completed = next(event for event in events if event["type"] == "task_step_completed")
        self.assertEqual(completed["status"], "success")
        self.assertNotIn("secret.txt", str(completed))

    async def test_twelve_step_task_completes_and_model_sees_results(self):
        plans = [tool("write_file", path=f"f{i}.txt") for i in range(12)]
        plans += [tool("list_dir", path="."), say("All 12 files created.")]
        ex = ScriptedExecutive(plans)
        res = await AgentLoop(ex, FakeAction(), Pred(), Mem()).run(Signal())
        self.assertFalse(res.blocked)
        self.assertEqual(res.iterations, 14)              # old cap was 8
        self.assertIsNone(ex.seen[0])                     # first pass: no log yet
        self.assertEqual(ex.seen[5]["steps_completed_so_far"], 5)
        self.assertEqual(ex.seen[5]["recent_steps"][-1]["tool"], "write_file")
        self.assertIn("All 12 files created.", res.action_result.output)

    async def test_recovers_after_a_failed_step(self):
        bad = ("write_file", str({"path": "/nope/a.txt"}))
        ex = ScriptedExecutive([tool("write_file", path="/nope/a.txt"),
                                tool("write_file", path="a.txt"), say("done")])
        res = await AgentLoop(ex, FakeAction(fail_first=[bad]), Pred(), Mem()).run(Signal())
        self.assertFalse(res.blocked)
        self.assertFalse(ex.seen[1]["recent_steps"][0]["ok"])   # model saw the error
        self.assertIn("boom", ex.seen[1]["recent_steps"][0]["error"])
        self.assertIn("done", res.action_result.output)

    async def test_persistent_failure_is_reported_honestly(self):
        args = {"path": "x"}
        key = ("write_file", str(args))
        class AlwaysFail(FakeAction):
            async def execute(self, plan):
                return ActionResult(plan, "Action failed: denied", False, "denied",
                                    step_results=[{"type": "tool", "error": "denied", "ok": False}])
        ex = ScriptedExecutive([tool("write_file", path="x"), tool("write_file", path="y"),
                                tool("write_file", path="z"), say("should never be reached")])
        res = await AgentLoop(ex, AlwaysFail(), Pred(), Mem()).run(Signal())
        self.assertFalse(res.action_result.success)
        self.assertIn("NOT complete", res.action_result.output)
        self.assertNotIn("should never", res.action_result.output)

    async def test_read_back_after_write_is_allowed(self):
        ex = ScriptedExecutive([tool("read_file", path="a"), tool("write_file", path="a"),
                                tool("read_file", path="a"), say("verified")])
        act = FakeAction()
        res = await AgentLoop(ex, act, Pred(), Mem()).run(Signal())
        self.assertFalse(res.blocked)
        self.assertEqual(len(act.calls), 3)

    async def test_step_limit_reports_unfinished_and_offers_continue(self):
        ex = ScriptedExecutive([tool("write_file", path=str(i)) for i in range(10)])
        res = await AgentLoop(ex, FakeAction(), Pred(), Mem(), max_iterations=4).run(Signal())
        self.assertTrue(res.blocked)
        self.assertIn("continue", res.blocked_message)
        self.assertIn("not confirmed complete", res.blocked_message)


if __name__ == "__main__":
    unittest.main()
