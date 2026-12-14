"""Tests for Brain <-> Tier 0 Cognitive Router integration.

This is what answers, with actual executed code rather than inspection:
"does Brain call the router first, for every request, and does Tier 1 vs
Tier 2-4 actually branch the way the architecture doc says it should."

Deliberately does NOT import application.composition.cognitive_router --
Brain has no dependency on that package (see brain/contracts.py's
ICognitiveRouter docstring on why), so this test suite defines its own
minimal fake satisfying the same duck-typed shape, exactly as
ICognitiveRouter describes it. That keeps this component's tests free of the
same layering violation the contract exists to prevent.

Run with: python3 brain/tests/test_cognitive_router_integration.py
(or via pytest if installed -- plain test_* functions, no unittest.TestCase)
"""
from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass, field
from enum import IntEnum

_HERE = os.path.dirname(os.path.abspath(__file__))
_BRAIN_PKG_ROOT = os.path.dirname(os.path.dirname(_HERE))  # repo root (brain/ moved out of components/sam_brain_v2, biological-metaphor dissolution pass)
if _BRAIN_PKG_ROOT not in sys.path:
    sys.path.insert(0, _BRAIN_PKG_ROOT)

from brain.brain import Brain  # noqa: E402



# Minimal fake satisfying ICognitiveRouter's duck type -- not the real
# CognitiveRouter, deliberately, to keep this component's tests independent of
# application/composition.


class FakeTier(IntEnum):
    FAST = 1
    DEVELOPMENT = 2
    ARCHITECTURE = 3
    DEEP_ENGINEERING = 4


@dataclass
class FakeDecision:
    tier: FakeTier
    reason: str
    signals: list = field(default_factory=list)


@dataclass
class FakeRouterResult:
    tier: FakeTier
    decision: FakeDecision
    dispatched_to: str
    payload: object = None
    notes: list = field(default_factory=list)
    duration_s: float = 0.01


class FakeRouter:
    """Records every call; returns whatever `next_result` is set to."""

    def __init__(self, next_result: FakeRouterResult):
        self.next_result = next_result
        self.calls: list[str] = []

    def handle(self, request: str, **kwargs) -> FakeRouterResult:
        self.calls.append(request)
        return self.next_result


def _tier1_result(reason="greeting") -> FakeRouterResult:
    return FakeRouterResult(FakeTier.FAST, FakeDecision(FakeTier.FAST, reason), "none", None, [])


def _tier2_result() -> FakeRouterResult:
    @dataclass
    class FakeOutcome:
        tasks_succeeded: int = 1
        tasks_total: int = 1
        duration_s: float = 0.42
    return FakeRouterResult(
        FakeTier.DEVELOPMENT,
        FakeDecision(FakeTier.DEVELOPMENT, "matched bugfix keyword"),
        "programming", FakeOutcome(), [],
    )


def _tier3_result() -> FakeRouterResult:
    @dataclass
    class FakePlan:
        steps: list = field(default_factory=lambda: [1, 2, 3])
    @dataclass
    class FakeValidation:
        issues: list = field(default_factory=lambda: [1])
    return FakeRouterResult(
        FakeTier.ARCHITECTURE,
        FakeDecision(FakeTier.ARCHITECTURE, "matched architecture keyword"),
        "programming", {"plan": FakePlan(), "validation": FakeValidation()},
        ["repository analysis freshly computed"],
    )


def _run(coro):
    return asyncio.run(coro)



# Tests


def test_brain_with_no_router_behaves_as_before():
    """Regression guard: a Brain with no router attached must still work
    exactly as it did before this feature existed."""
    brain = Brain()
    assert brain.cognitive_router is None
    response = _run(brain.think("hello there, how are you?"))
    assert isinstance(response, str) and len(response) > 0


def test_router_is_called_on_every_think_call():
    router = FakeRouter(_tier1_result())
    brain = Brain(cognitive_router=router)
    _run(brain.think("hello!"))
    _run(brain.think("good morning"))
    assert len(router.calls) == 2, "every think() call must reach the router exactly once"


def test_tier1_falls_through_to_normal_pipeline():
    router = FakeRouter(_tier1_result())
    brain = Brain(cognitive_router=router)
    response = _run(brain.think("hello there, how are you?"))
    assert len(router.calls) == 1
    assert brain.last_routing_decision.tier == FakeTier.FAST
    # Tier 1 means the ROUTER didn't produce the reply -- the normal
    # Perception->...->Action pipeline did. We can't assert exact wording
    # (it's heuristic/LLM-less), but it must be a real, non-empty response,
    # and it must not contain the engineering-dispatch narration Tier 2-4
    # produce, since that pipeline was never invoked for Tier 1.
    assert isinstance(response, str) and len(response) > 0
    assert "Cortex handled this" not in response


def test_tier2_short_circuits_with_dispatch_summary():
    router = FakeRouter(_tier2_result())
    brain = Brain(cognitive_router=router)
    response = _run(brain.think("please fix this bug"))
    assert brain.last_routing_decision.tier == FakeTier.DEVELOPMENT
    assert brain.last_routing_result.dispatched_to == "programming"
    assert "Programming Cortex handled this" in response
    assert "1/1 task(s) succeeded" in response


def test_tier3_short_circuits_with_plan_summary():
    router = FakeRouter(_tier3_result())
    brain = Brain(cognitive_router=router)
    response = _run(brain.think("design a new subsystem for caching"))
    assert brain.last_routing_decision.tier == FakeTier.ARCHITECTURE
    assert "3-step plan" in response
    assert "1 open validation issue" in response


def test_attach_cognitive_router_flips_capability_flag():
    brain = Brain()
    assert brain.self_model.can_do("engineering_routing") is False
    brain.attach_cognitive_router(FakeRouter(_tier1_result()))
    assert brain.self_model.can_do("engineering_routing") is True
    assert brain.cognitive_router is not None


def test_constructor_router_sets_capability_flag_immediately():
    brain = Brain(cognitive_router=FakeRouter(_tier1_result()))
    assert brain.self_model.can_do("engineering_routing") is True



if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
              if name.startswith("test_") and callable(fn)]
    passed, failed = 0, 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
            passed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL  {name}: {exc}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed, {len(tests)} total")
    sys.exit(1 if failed else 0)
