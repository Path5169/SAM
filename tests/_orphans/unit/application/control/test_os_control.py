from application.control.os_control import OSControl
from application.control.permissions import PermissionEngine, Risk


class FakeActuation:
    def __init__(self):
        self.executed = []

    def capabilities(self):
        return ["read_file", "execute_command"]

    def execute(self, action):
        self.executed.append(action)
        return action.action_type.value


def test_capabilities_are_delegated_to_actuation():
    fake = FakeActuation()
    control = OSControl(fake)
    assert control.capabilities() == ["read_file", "execute_command"]


def test_critical_action_requires_confirmation():
    control = OSControl(FakeActuation(), PermissionEngine())
    decision = control.authorize("execute_command")
    assert decision.risk is Risk.CRITICAL
    assert decision.requires_confirmation


def test_low_risk_action_can_execute():
    fake = FakeActuation()
    control = OSControl(fake, PermissionEngine())
    result = control.execute("read_file", {"path": "x"})
    assert result == "read_file"
    assert len(fake.executed) == 1
