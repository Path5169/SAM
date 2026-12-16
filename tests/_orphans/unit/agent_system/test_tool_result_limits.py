"""Tests for tool_result_limits -- Section 13's size-limit requirement."""
from __future__ import annotations

from agent_system.tool_result_limits import (
    DEFAULT_LIMITS,
    ResultLimits,
    truncate_list,
    truncate_text,
)


class TestTruncateText:
    def test_short_text_is_returned_unchanged(self):
        text = "hello world"
        assert truncate_text(text) == text

    def test_text_at_exactly_the_limit_is_unchanged(self):
        limits = ResultLimits(max_chars=10)
        text = "a" * 10
        assert truncate_text(text, limits) == text

    def test_long_text_is_cut_and_marked(self):
        limits = ResultLimits(max_chars=10)
        text = "a" * 100
        result = truncate_text(text, limits)
        assert result.startswith("a" * 10)
        assert "truncated" in result
        assert "100 characters" in result

    def test_none_is_passed_through(self):
        assert truncate_text(None) is None

    def test_default_limits_are_reasonable(self):
        # A sanity check on the default, not just an arbitrary number --
        # 4000 chars is generous enough for a typical text file to pass
        # through whole, while still bounding a multi-megabyte file.
        assert DEFAULT_LIMITS.max_chars == 4000


class TestTruncateList:
    def test_short_list_is_unchanged(self):
        items = [1, 2, 3]
        result, truncated = truncate_list(items)
        assert result == items
        assert truncated is False

    def test_long_list_is_cut_and_flagged(self):
        limits = ResultLimits(max_list_items=5)
        items = list(range(20))
        result, truncated = truncate_list(items, limits)
        assert result == list(range(5))
        assert truncated is True

    def test_list_at_exactly_the_limit_is_not_flagged(self):
        limits = ResultLimits(max_list_items=5)
        items = list(range(5))
        result, truncated = truncate_list(items, limits)
        assert result == items
        assert truncated is False
