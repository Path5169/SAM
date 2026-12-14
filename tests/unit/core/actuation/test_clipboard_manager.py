"""Tests for ClipboardManager: clipboard operations and history."""

import pytest

# ClipboardManager requires pyperclip. Skip entire module if unavailable.
pyperclip = pytest.importorskip("pyperclip")

# pyperclip can be installed while the host has no X11/Wayland clipboard
# provider (common in CI/headless Linux). These tests exercise the real OS
# integration, so skip rather than report infrastructure absence as a code
# failure. The production ClipboardManager still raises
# ClipboardUnavailableError when the provider is unavailable.
if hasattr(pyperclip, "is_available") and not pyperclip.is_available():
    pytest.skip("No system clipboard provider is available", allow_module_level=True)

from actuation.engines.clipboard_manager import (
    ClipboardManager,
    ClipboardOperation,
)


@pytest.fixture
def mgr() -> ClipboardManager:
    m = ClipboardManager(max_history=10)
    m.clear_history()
    return m


class TestCopy:
    def test_copy_writes_to_clipboard(self, mgr):
        mgr.copy("test_copy")
        assert pyperclip.paste() == "test_copy"

    def test_copy_adds_to_history(self, mgr):
        mgr.copy("entry")
        history = mgr.history()
        assert len(history) == 1
        assert history[0].operation == ClipboardOperation.COPY
        assert history[0].content == "entry"

    def test_copy_empty_string_raises(self, mgr):
        with pytest.raises(ValueError):
            mgr.copy("")


class TestCut:
    def test_cut_writes_to_clipboard(self, mgr):
        mgr.cut("cut_content")
        assert pyperclip.paste() == "cut_content"

    def test_cut_recorded_as_cut_operation(self, mgr):
        mgr.cut("slice")
        entry = mgr.last()
        assert entry is not None
        assert entry.operation == ClipboardOperation.CUT

    def test_cut_empty_string_raises(self, mgr):
        with pytest.raises(ValueError):
            mgr.cut("")


class TestPaste:
    def test_paste_returns_clipboard_content(self, mgr):
        pyperclip.copy("paste_target")
        result = mgr.paste()
        assert result == "paste_target"

    def test_paste_recorded_in_history(self, mgr):
        pyperclip.copy("for_paste")
        mgr.paste()
        entry = mgr.last()
        assert entry is not None
        assert entry.operation == ClipboardOperation.PASTE


class TestGet:
    def test_get_reads_clipboard(self, mgr):
        pyperclip.copy("get_target")
        result = mgr.get()
        assert result == "get_target"

    def test_get_recorded_as_get_operation(self, mgr):
        pyperclip.copy("x")
        mgr.get()
        entry = mgr.last()
        assert entry is not None
        assert entry.operation == ClipboardOperation.GET


class TestClear:
    def test_clear_empties_clipboard(self, mgr):
        pyperclip.copy("something")
        mgr.clear()
        assert pyperclip.paste() == ""

    def test_clear_adds_entry_to_history(self, mgr):
        mgr.clear()
        entry = mgr.last()
        assert entry is not None
        assert entry.operation == ClipboardOperation.CLEAR


class TestHistory:
    def test_history_order_oldest_first(self, mgr):
        mgr.copy("first")
        mgr.copy("second")
        mgr.copy("third")
        history = mgr.history()
        assert history[0].content == "first"
        assert history[-1].content == "third"

    def test_history_respects_max_cap(self):
        m = ClipboardManager(max_history=3)
        for i in range(5):
            m.copy(f"item_{i}")
        history = m.history()
        assert len(history) == 3
        assert history[-1].content == "item_4"

    def test_clear_history_wipes_entries(self, mgr):
        mgr.copy("x")
        mgr.copy("y")
        mgr.clear_history()
        assert mgr.history() == []

    def test_last_returns_none_on_empty(self, mgr):
        assert mgr.last() is None

    def test_last_returns_most_recent(self, mgr):
        mgr.copy("a")
        mgr.copy("b")
        assert mgr.last().content == "b"

    def test_timestamps_are_set(self, mgr):
        mgr.copy("timed")
        entry = mgr.last()
        assert entry is not None
        assert entry.timestamp is not None
