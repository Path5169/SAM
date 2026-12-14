from __future__ import annotations

import unittest

from perception.core.lifecycle import SensoryLifecycle, ApplicationState, InvalidLifecycleTransition


class TestSensoryLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self.lifecycle = SensoryLifecycle()

    def test_initial_state_is_dormant(self) -> None:
        self.assertEqual(self.lifecycle.state, ApplicationState.DORMANT)
        self.assertFalse(self.lifecycle.is_perceiving())

    def test_valid_transition_sequence(self) -> None:
        self.lifecycle.transition(ApplicationState.INITIALIZING)
        self.lifecycle.transition(ApplicationState.ACTIVE)
        self.assertTrue(self.lifecycle.is_perceiving())
        self.lifecycle.transition(ApplicationState.SUSPENDED)
        self.assertFalse(self.lifecycle.is_perceiving())
        self.lifecycle.transition(ApplicationState.ACTIVE)
        self.lifecycle.transition(ApplicationState.SHUTTING_DOWN)
        self.lifecycle.transition(ApplicationState.TERMINATED)

    def test_invalid_transition_raises(self) -> None:
        with self.assertRaises(InvalidLifecycleTransition):
            self.lifecycle.transition(ApplicationState.ACTIVE)

    def test_terminated_is_a_dead_end(self) -> None:
        self.lifecycle.transition(ApplicationState.INITIALIZING)
        self.lifecycle.transition(ApplicationState.ACTIVE)
        self.lifecycle.transition(ApplicationState.SHUTTING_DOWN)
        self.lifecycle.transition(ApplicationState.TERMINATED)
        with self.assertRaises(InvalidLifecycleTransition):
            self.lifecycle.transition(ApplicationState.ACTIVE)

    def test_listener_invoked_on_transition(self) -> None:
        events: list[tuple[ApplicationState, ApplicationState]] = []
        self.lifecycle.register_listener(lambda prev, cur: events.append((prev, cur)))
        self.lifecycle.transition(ApplicationState.INITIALIZING)
        self.assertEqual(events, [(ApplicationState.DORMANT, ApplicationState.INITIALIZING)])


if __name__ == "__main__":
    unittest.main()
