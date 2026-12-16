"""
Tests for ActuationCore: the central execution coordinator.

Tests use file and directory operations (no display required) to verify
routing, validation, retry, and result structure without mocking internals.
"""

import pytest
from pathlib import Path
from unittest.mock import patch

from actuation.core.action import Action, ActionType, ActionStatus
from actuation.core.actuation_core import ActuationCore


@pytest.fixture
def hand(tmp_path) -> ActuationCore:
    """ActuationCore with keyboard/mouse/clipboard disabled for headless testing."""
    return ActuationCore(enable_keyboard=False, enable_mouse=False, enable_clipboard=False)


@pytest.fixture
def tmp(tmp_path: Path) -> Path:
    return tmp_path


def file_action(action_type: ActionType, **params) -> Action:
    return Action(action_type=action_type, params=params)


# Validation gate

class TestValidationGate:
    def test_missing_param_returns_failure(self, hand):
        # CREATE_FILE requires 'path'
        a = Action(action_type=ActionType.CREATE_FILE, params={})
        result = hand.execute(a)
        assert result.failed
        assert result.error_type == "ValidationError"
        assert result.status == ActionStatus.FAILED

    def test_empty_path_returns_failure(self, hand):
        a = Action(action_type=ActionType.CREATE_FILE, params={"path": ""})
        result = hand.execute(a)
        assert result.failed
        assert result.error_type == "ValidationError"

    def test_validation_failure_is_recorded_in_monitor(self, hand):
        a = Action(action_type=ActionType.CREATE_FILE, params={})
        hand.execute(a)
        assert hand.diagnostics._monitor.total_executed() == 1


# File routing

class TestFileRouting:
    def test_create_file(self, hand, tmp):
        p = tmp / "created.txt"
        a = file_action(ActionType.CREATE_FILE, path=str(p), content="hello")
        result = hand.execute(a)
        assert result.succeeded
        assert p.read_text() == "hello"

    def test_read_file(self, hand, tmp):
        p = tmp / "read.txt"
        p.write_text("read me")
        a = file_action(ActionType.READ_FILE, path=str(p))
        result = hand.execute(a)
        assert result.succeeded
        assert result.output == "read me"

    def test_write_file(self, hand, tmp):
        p = tmp / "write.txt"
        a = file_action(ActionType.WRITE_FILE, path=str(p), content="written")
        result = hand.execute(a)
        assert result.succeeded
        assert p.read_text() == "written"

    def test_append_file(self, hand, tmp):
        p = tmp / "append.txt"
        p.write_text("line1\n")
        a = file_action(ActionType.APPEND_FILE, path=str(p), content="line2\n")
        result = hand.execute(a)
        assert result.succeeded
        assert p.read_text() == "line1\nline2\n"

    def test_rename_file(self, hand, tmp):
        p = tmp / "old.txt"
        p.write_text("x")
        a = file_action(ActionType.RENAME_FILE, path=str(p), new_name="new.txt")
        result = hand.execute(a)
        assert result.succeeded
        assert (tmp / "new.txt").exists()

    def test_copy_file(self, hand, tmp):
        src = tmp / "src.txt"
        src.write_text("copy")
        dst = tmp / "dst.txt"
        a = file_action(ActionType.COPY_FILE, source=str(src), destination=str(dst))
        result = hand.execute(a)
        assert result.succeeded
        assert dst.read_text() == "copy"
        assert src.exists()

    def test_move_file(self, hand, tmp):
        src = tmp / "mv_src.txt"
        src.write_text("move")
        dst = tmp / "mv_dst.txt"
        a = file_action(ActionType.MOVE_FILE, source=str(src), destination=str(dst))
        result = hand.execute(a)
        assert result.succeeded
        assert dst.read_text() == "move"
        assert not src.exists()

    def test_delete_file(self, hand, tmp):
        p = tmp / "del.txt"
        p.write_text("bye")
        a = file_action(ActionType.DELETE_FILE, path=str(p))
        result = hand.execute(a)
        assert result.succeeded
        assert not p.exists()

    def test_file_not_found_returns_failure(self, hand, tmp):
        a = file_action(ActionType.READ_FILE, path=str(tmp / "ghost.txt"))
        result = hand.execute(a)
        assert result.failed
        assert result.error_type == "FileNotFoundError"


# Directory routing

class TestDirectoryRouting:
    def test_create_dir(self, hand, tmp):
        p = tmp / "new_dir"
        a = file_action(ActionType.CREATE_DIR, path=str(p))
        result = hand.execute(a)
        assert result.succeeded
        assert p.is_dir()

    def test_list_dir(self, hand, tmp):
        (tmp / "a.txt").write_text("a")
        (tmp / "sub").mkdir()
        a = file_action(ActionType.LIST_DIR, path=str(tmp))
        result = hand.execute(a)
        assert result.succeeded
        names = {e["name"] for e in result.output["entries"]}
        assert "a.txt" in names
        assert "sub" in names

    def test_remove_dir(self, hand, tmp):
        p = tmp / "to_remove"
        p.mkdir()
        a = file_action(ActionType.REMOVE_DIR, path=str(p))
        result = hand.execute(a)
        assert result.succeeded
        assert not p.exists()

    def test_rename_dir(self, hand, tmp):
        p = tmp / "old_dir"
        p.mkdir()
        a = file_action(ActionType.RENAME_DIR, path=str(p), new_name="new_dir")
        result = hand.execute(a)
        assert result.succeeded
        assert (tmp / "new_dir").is_dir()

    def test_move_dir(self, hand, tmp):
        src = tmp / "src_dir"
        src.mkdir()
        dst = tmp / "dst_dir"
        a = file_action(ActionType.MOVE_DIR, source=str(src), destination=str(dst))
        result = hand.execute(a)
        assert result.succeeded
        assert dst.is_dir()
        assert not src.exists()


# Terminal routing

class TestTerminalRouting:
    def test_execute_command_success(self, hand):
        a = Action(action_type=ActionType.EXECUTE_COMMAND, params={"command": "echo hello"})
        result = hand.execute(a)
        assert result.succeeded
        assert "hello" in result.output["stdout"]

    def test_execute_command_failure(self, hand):
        a = Action(action_type=ActionType.EXECUTE_COMMAND, params={"command": "false"})
        result = hand.execute(a)
        # returncode != 0 but ActuationCore.execute() still succeeds (terminal ran)
        assert result.succeeded
        assert result.output["returncode"] != 0


# Retry logic

class TestRetryLogic:
    def test_retry_on_failure(self, hand, tmp):
        call_count = 0

        def failing_then_succeeding(path, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RuntimeError("transient error")
            return "recovered"

        p = tmp / "retry.txt"
        p.write_text("data")
        a = Action(
            action_type=ActionType.READ_FILE,
            params={"path": str(p)},
            max_retries=2,
        )

        with patch.object(hand._file(), "read_file", side_effect=failing_then_succeeding):
            result = hand.execute(a)

        assert result.succeeded
        assert result.output == "recovered"
        assert call_count == 3

    def test_exhausted_retries_returns_failure(self, hand, tmp):
        p = tmp / "never.txt"  # does not exist
        a = Action(
            action_type=ActionType.READ_FILE,
            params={"path": str(p)},
            max_retries=2,
        )
        result = hand.execute(a)
        assert result.failed
        assert result.retry_count == 2


# Sequence execution

class TestSequenceExecution:
    def test_sequence_all_succeed(self, hand, tmp):
        p1 = tmp / "s1.txt"
        p2 = tmp / "s2.txt"
        actions = [
            file_action(ActionType.CREATE_FILE, path=str(p1), content="a"),
            file_action(ActionType.CREATE_FILE, path=str(p2), content="b"),
        ]
        results = hand.execute_sequence(actions)
        assert len(results) == 2
        assert all(r.succeeded for r in results)

    def test_sequence_stops_on_first_failure(self, hand, tmp):
        p_good = tmp / "good.txt"
        p_bad = tmp / "bad.txt"  # won't exist for reading
        p_after = tmp / "after.txt"
        actions = [
            file_action(ActionType.CREATE_FILE, path=str(p_good)),
            file_action(ActionType.READ_FILE, path=str(p_bad)),
            file_action(ActionType.CREATE_FILE, path=str(p_after)),
        ]
        results = hand.execute_sequence(actions, stop_on_failure=True)
        assert len(results) == 2
        assert results[1].failed

    def test_sequence_continues_on_failure_when_disabled(self, hand, tmp):
        p_bad = tmp / "bad.txt"
        p_good = tmp / "good_after.txt"
        actions = [
            file_action(ActionType.READ_FILE, path=str(p_bad)),
            file_action(ActionType.CREATE_FILE, path=str(p_good)),
        ]
        results = hand.execute_sequence(actions, stop_on_failure=False)
        assert len(results) == 2
        assert results[1].succeeded


# ExecutionResult structure

class TestExecutionResultStructure:
    def test_successful_result_has_action_id(self, hand, tmp):
        p = tmp / "r.txt"
        a = file_action(ActionType.CREATE_FILE, path=str(p))
        result = hand.execute(a)
        assert result.action_id == a.action_id

    def test_successful_result_has_timing(self, hand, tmp):
        p = tmp / "t.txt"
        a = file_action(ActionType.CREATE_FILE, path=str(p))
        result = hand.execute(a)
        assert result.started_at is not None
        assert result.completed_at is not None
        assert result.duration_ms is not None
        assert result.duration_ms >= 0

    def test_failure_result_has_error(self, hand, tmp):
        a = file_action(ActionType.READ_FILE, path=str(tmp / "missing.txt"))
        result = hand.execute(a)
        assert result.error is not None
        assert result.error_type is not None

    def test_result_meta_contains_action_type(self, hand, tmp):
        p = tmp / "meta.txt"
        a = file_action(ActionType.CREATE_FILE, path=str(p))
        result = hand.execute(a)
        assert result.meta.get("action_type") == ActionType.CREATE_FILE


# Disabled subsystems

class TestDisabledSubsystems:
    def test_keyboard_disabled_raises_on_access(self, hand):
        a = Action(action_type=ActionType.TYPE_TEXT, params={"text": "hello"})
        result = hand.execute(a)
        assert result.failed
        assert "disabled" in result.error.lower() or "Keyboard" in result.error

    def test_mouse_disabled_raises_on_access(self, hand):
        a = Action(action_type=ActionType.CLICK, params={"x": 100, "y": 100})
        result = hand.execute(a)
        assert result.failed

    def test_clipboard_disabled_raises_on_access(self, hand):
        a = Action(action_type=ActionType.CLIPBOARD_PASTE, params={})
        result = hand.execute(a)
        assert result.failed


# Capabilities

class TestCapabilities:
    def test_capabilities_returns_list(self, hand):
        caps = hand.capabilities()
        assert isinstance(caps, list)
        assert len(caps) > 0

    def test_capabilities_includes_core_types(self, hand):
        caps = hand.capabilities()
        assert "create_file" in caps
        assert "execute_command" in caps
        assert "click" in caps


# Diagnostics

class TestDiagnostics:
    def test_diagnostics_records_executions(self, hand, tmp):
        p = tmp / "diag.txt"
        hand.execute(file_action(ActionType.CREATE_FILE, path=str(p)))
        summary = hand.diagnostics.performance_summary()
        assert summary.total_executed == 1

    def test_diagnostics_success_rate_after_success(self, hand, tmp):
        p = tmp / "sr.txt"
        hand.execute(file_action(ActionType.CREATE_FILE, path=str(p)))
        summary = hand.diagnostics.performance_summary()
        assert summary.success_rate == 1.0

    def test_failure_report_captures_failures(self, hand, tmp):
        hand.execute(file_action(ActionType.READ_FILE, path=str(tmp / "missing.txt")))
        report = hand.diagnostics.failure_report()
        assert report.total_failures == 1


# Lifecycle

class TestLifecycle:
    def test_initialize_transitions_to_active(self, hand):
        from actuation.core.lifecycle import HandLifecycleState
        hand.on_initialize()
        assert hand.lifecycle.state == HandLifecycleState.ACTIVE

    def test_suspend_and_resume(self, hand):
        from actuation.core.lifecycle import HandLifecycleState
        hand.on_initialize()
        hand.on_suspend()
        assert hand.lifecycle.state == HandLifecycleState.SUSPENDED
        hand.on_resume()
        assert hand.lifecycle.state == HandLifecycleState.ACTIVE

    def test_shutdown_terminates(self, hand):
        from actuation.core.lifecycle import HandLifecycleState
        hand.on_initialize()
        hand.on_shutdown()
        assert hand.lifecycle.state == HandLifecycleState.TERMINATED
