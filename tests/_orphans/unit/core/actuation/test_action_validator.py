"""Tests for ActionValidator: structural correctness checks only."""

import pytest
from actuation.core.action import Action, ActionType
from actuation.validation.action_validator import ActionValidator, ValidationResult


@pytest.fixture
def validator() -> ActionValidator:
    return ActionValidator()


# Helpers

def action(action_type: ActionType, **params) -> Action:
    return Action(action_type=action_type, params=params)


# ValidationResult

class TestValidationResult:
    def test_ok_is_valid(self):
        r = ValidationResult.ok()
        assert r.valid is True
        assert r.invalid is False
        assert r.errors == ()

    def test_fail_carries_errors(self):
        r = ValidationResult.fail("error one", "error two")
        assert r.valid is False
        assert r.invalid is True
        assert "error one" in r.errors
        assert "error two" in r.errors


# Keyboard

class TestKeyboardValidation:
    def test_type_text_valid(self, validator):
        result = validator.validate(action(ActionType.TYPE_TEXT, text="hello"))
        assert result.valid

    def test_type_text_missing_text(self, validator):
        result = validator.validate(action(ActionType.TYPE_TEXT))
        assert result.invalid
        assert any("text" in e for e in result.errors)

    def test_type_text_empty_string(self, validator):
        result = validator.validate(action(ActionType.TYPE_TEXT, text="   "))
        assert result.invalid

    def test_press_key_valid(self, validator):
        result = validator.validate(action(ActionType.PRESS_KEY, key="enter"))
        assert result.valid

    def test_press_key_empty(self, validator):
        result = validator.validate(action(ActionType.PRESS_KEY, key=""))
        assert result.invalid

    def test_hotkey_valid(self, validator):
        result = validator.validate(action(ActionType.HOTKEY, keys=["ctrl", "c"]))
        assert result.valid

    def test_hotkey_empty_list(self, validator):
        result = validator.validate(action(ActionType.HOTKEY, keys=[]))
        assert result.invalid

    def test_hotkey_missing_keys(self, validator):
        result = validator.validate(action(ActionType.HOTKEY))
        assert result.invalid

    def test_hotkey_non_list(self, validator):
        result = validator.validate(action(ActionType.HOTKEY, keys="ctrl+c"))
        assert result.invalid


# Mouse

class TestMouseValidation:
    def test_click_valid(self, validator):
        result = validator.validate(action(ActionType.CLICK, x=100, y=200))
        assert result.valid

    def test_click_missing_y(self, validator):
        result = validator.validate(action(ActionType.CLICK, x=100))
        assert result.invalid

    def test_click_negative_x(self, validator):
        result = validator.validate(action(ActionType.CLICK, x=-1, y=200))
        assert result.invalid

    def test_double_click_valid(self, validator):
        result = validator.validate(action(ActionType.DOUBLE_CLICK, x=0, y=0))
        assert result.valid

    def test_right_click_valid(self, validator):
        result = validator.validate(action(ActionType.RIGHT_CLICK, x=50, y=50))
        assert result.valid

    def test_drag_valid(self, validator):
        result = validator.validate(
            action(ActionType.DRAG, start_x=0, start_y=0, end_x=100, end_y=100)
        )
        assert result.valid

    def test_drag_missing_end(self, validator):
        result = validator.validate(action(ActionType.DRAG, start_x=0, start_y=0))
        assert result.invalid

    def test_scroll_valid(self, validator):
        result = validator.validate(action(ActionType.SCROLL, x=0, y=0, amount=3))
        assert result.valid

    def test_scroll_missing_amount(self, validator):
        result = validator.validate(action(ActionType.SCROLL, x=0, y=0))
        assert result.invalid

    def test_move_mouse_valid(self, validator):
        result = validator.validate(action(ActionType.MOVE_MOUSE, x=500, y=300))
        assert result.valid


# File

class TestFileValidation:
    def test_create_file_valid(self, validator):
        result = validator.validate(action(ActionType.CREATE_FILE, path="/tmp/test.txt"))
        assert result.valid

    def test_create_file_empty_path(self, validator):
        result = validator.validate(action(ActionType.CREATE_FILE, path=""))
        assert result.invalid

    def test_read_file_valid(self, validator):
        result = validator.validate(action(ActionType.READ_FILE, path="/tmp/test.txt"))
        assert result.valid

    def test_write_file_valid(self, validator):
        result = validator.validate(
            action(ActionType.WRITE_FILE, path="/tmp/test.txt", content="data")
        )
        assert result.valid

    def test_write_file_missing_content(self, validator):
        result = validator.validate(action(ActionType.WRITE_FILE, path="/tmp/test.txt"))
        assert result.invalid

    def test_write_file_bytes_content_valid(self, validator):
        result = validator.validate(
            action(ActionType.WRITE_FILE, path="/tmp/b.bin", content=b"\x00\x01")
        )
        assert result.valid

    def test_rename_file_valid(self, validator):
        result = validator.validate(
            action(ActionType.RENAME_FILE, path="/tmp/old.txt", new_name="new.txt")
        )
        assert result.valid

    def test_rename_file_missing_new_name(self, validator):
        result = validator.validate(action(ActionType.RENAME_FILE, path="/tmp/old.txt"))
        assert result.invalid

    def test_move_file_valid(self, validator):
        result = validator.validate(
            action(ActionType.MOVE_FILE, source="/tmp/a.txt", destination="/tmp/b.txt")
        )
        assert result.valid

    def test_move_file_missing_destination(self, validator):
        result = validator.validate(action(ActionType.MOVE_FILE, source="/tmp/a.txt"))
        assert result.invalid

    def test_copy_file_valid(self, validator):
        result = validator.validate(
            action(ActionType.COPY_FILE, source="/tmp/a.txt", destination="/tmp/b.txt")
        )
        assert result.valid

    def test_delete_file_valid(self, validator):
        result = validator.validate(action(ActionType.DELETE_FILE, path="/tmp/a.txt"))
        assert result.valid


# Directory

class TestDirectoryValidation:
    def test_create_dir_valid(self, validator):
        result = validator.validate(action(ActionType.CREATE_DIR, path="/tmp/newdir"))
        assert result.valid

    def test_remove_dir_valid(self, validator):
        result = validator.validate(action(ActionType.REMOVE_DIR, path="/tmp/newdir"))
        assert result.valid

    def test_list_dir_valid(self, validator):
        result = validator.validate(action(ActionType.LIST_DIR, path="/tmp"))
        assert result.valid

    def test_list_dir_empty_path(self, validator):
        result = validator.validate(action(ActionType.LIST_DIR, path=""))
        assert result.invalid

    def test_move_dir_valid(self, validator):
        result = validator.validate(
            action(ActionType.MOVE_DIR, source="/tmp/a", destination="/tmp/b")
        )
        assert result.valid

    def test_rename_dir_valid(self, validator):
        result = validator.validate(
            action(ActionType.RENAME_DIR, path="/tmp/a", new_name="b")
        )
        assert result.valid


# Terminal

class TestTerminalValidation:
    def test_execute_command_valid(self, validator):
        result = validator.validate(action(ActionType.EXECUTE_COMMAND, command="ls -la"))
        assert result.valid

    def test_execute_command_empty(self, validator):
        result = validator.validate(action(ActionType.EXECUTE_COMMAND, command=""))
        assert result.invalid

    def test_execute_command_with_timeout(self, validator):
        result = validator.validate(
            action(ActionType.EXECUTE_COMMAND, command="sleep 1", timeout=5.0)
        )
        assert result.valid

    def test_execute_command_bad_timeout_type(self, validator):
        result = validator.validate(
            action(ActionType.EXECUTE_COMMAND, command="ls", timeout="five")
        )
        assert result.invalid


# Application

class TestApplicationValidation:
    def test_open_application_valid(self, validator):
        result = validator.validate(action(ActionType.OPEN_APPLICATION, name="notepad"))
        assert result.valid

    def test_open_application_empty(self, validator):
        result = validator.validate(action(ActionType.OPEN_APPLICATION, name=""))
        assert result.invalid

    def test_focus_application_valid(self, validator):
        result = validator.validate(action(ActionType.FOCUS_APPLICATION, name="chrome"))
        assert result.valid

    def test_close_application_valid(self, validator):
        result = validator.validate(action(ActionType.CLOSE_APPLICATION, name="chrome"))
        assert result.valid

    def test_send_input_valid(self, validator):
        result = validator.validate(
            action(ActionType.SEND_INPUT, name="terminal", input="ls\n")
        )
        assert result.valid

    def test_send_input_missing_input(self, validator):
        result = validator.validate(action(ActionType.SEND_INPUT, name="terminal"))
        assert result.invalid


# Clipboard

class TestClipboardValidation:
    def test_clipboard_copy_valid(self, validator):
        result = validator.validate(action(ActionType.CLIPBOARD_COPY, text="hello"))
        assert result.valid

    def test_clipboard_copy_empty(self, validator):
        result = validator.validate(action(ActionType.CLIPBOARD_COPY, text=""))
        assert result.invalid

    def test_clipboard_paste_no_params(self, validator):
        result = validator.validate(action(ActionType.CLIPBOARD_PASTE))
        assert result.valid

    def test_clipboard_get_no_params(self, validator):
        result = validator.validate(action(ActionType.CLIPBOARD_GET))
        assert result.valid

    def test_clipboard_clear_no_params(self, validator):
        result = validator.validate(action(ActionType.CLIPBOARD_CLEAR))
        assert result.valid


# Unknown action type

class TestUnknownActionType:
    def test_unknown_type_fails(self, validator):
        a = Action(action_type=ActionType.TYPE_TEXT, params={"text": "hi"})
        # Patch the action_type to something not in routing table
        object.__setattr__(a, "action_type", "nonexistent_type")  # type: ignore
        result = validator.validate(a)
        assert result.invalid
