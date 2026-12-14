import unittest
from types import SimpleNamespace

from brain.executive.planner import Planner


class PlannerToolOnlyTests(unittest.TestCase):
    def test_tool_only_plan_is_preserved(self):
        planner = object.__new__(Planner)
        planner._strip_llm_noise = lambda text: text
        ctx = SimpleNamespace(active_goal=None, working_context={}, uncertainty=SimpleNamespace(summary=lambda: ""))
        raw = '{"steps":[{"type":"tool","payload":{"name":"create_dir","args":{"path":"Desktop/Napoleon"}}}],"rationale":"create folder","confidence":0.9}'
        plan = planner._parse(raw, ctx, allow_raw_fallback=False)
        self.assertIsNotNone(plan)
        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(plan.steps[0].type, "tool")
        self.assertEqual(plan.steps[0].payload["name"], "create_dir")


if __name__ == "__main__":
    unittest.main()
