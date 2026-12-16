"""Focused regression checks for local tool selection and result handling."""
import asyncio
import unittest
from types import SimpleNamespace

from agent_system.registry import ToolRegistry, ToolSpec, ToolValidationError
from agent_system.llm_bridge_v2 import _local_tool_names
from brain.action.action_system import ActionSystem
from brain.executive.types import Plan, Step


def run(coro):
    return asyncio.run(coro)


class ToolReliabilityTests(unittest.TestCase):
    def test_local_audit_does_not_offer_installer(self):
        registry = ToolRegistry()
        async def noop(**kwargs):
            return "ok"
        for name in ("capability.install", "workspace.search_code", "hand.read_file"):
            registry.register(ToolSpec(name, "A useful local action.",
                                       {"type": "object", "properties": {}}, noop))
        selected = _local_tool_names(registry, [{"role": "user", "content": "Audit my repository code"}])
        self.assertIn("workspace.search_code", selected)
        self.assertIn("hand.read_file", selected)
        self.assertNotIn("capability.install", selected)

    def test_invalid_arguments_never_execute(self):
        registry = ToolRegistry()
        called = []
        async def tool(**kwargs):
            called.append(kwargs)
        registry.register(ToolSpec("hand.read_file", "Read a local file.",
            {"type": "object", "properties": {"path": {"type": "string"}},
             "required": ["path"]}, tool))
        with self.assertRaises(ToolValidationError):
            run(registry.invoke("hand.read_file", file_paths=["x"]))
        self.assertEqual(called, [])

    def test_failed_result_and_prior_success_do_not_report_completion(self):
        registry = ToolRegistry()
        async def fail():
            return SimpleNamespace(success=False, error="application missing")
        registry.register(ToolSpec("open_app", "Open the requested application.",
                                   {"type": "object", "properties": {}}, fail))
        with self.assertRaisesRegex(RuntimeError, "application missing"):
            run(registry.invoke("open_app"))
        action = ActionSystem(SimpleNamespace(subscribe=lambda *args, **kwargs: None))
        async def ok():
            return "First operation done"
        async def bad():
            raise RuntimeError("disk full")
        action.register_tool("ok", ok)
        action.register_tool("bad", bad)
        plan = Plan(None, [Step("tool", {"name": "ok", "args": {}}),
                           Step("tool", {"name": "bad", "args": {}})], "task", .9)
        result = run(action.execute(plan))
        self.assertFalse(result.success)
        self.assertIn("disk full", result.output)
        self.assertEqual([r["ok"] for r in result.step_results], [True, False])


if __name__ == "__main__":
    unittest.main()
