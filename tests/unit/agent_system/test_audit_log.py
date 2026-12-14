"""Tests for audit_log -- Section 14's audit-trail requirement.

Covers both the pure formatting/redaction logic and the end-to-end path:
ToolRegistry.invoke() -> on_invoke listener -> a log record, for both
successful and failing tool calls.
"""
from __future__ import annotations

import logging

import pytest

from agent_system.audit_log import _sanitize_args, format_record, install_audit_logging
from agent_system.registry import InvocationRecord, ToolRegistry, ToolSpec


class TestSanitizeArgs:
    def test_secret_shaped_keys_are_redacted(self):
        args = {"api_key": "sk-real-secret-value", "password": "hunter2"}
        result = _sanitize_args(args)
        assert result["api_key"] == "***REDACTED***"
        assert result["password"] == "***REDACTED***"

    def test_non_secret_keys_are_left_alone(self):
        args = {"path": "/home/user/notes.txt", "amount": 5}
        result = _sanitize_args(args)
        assert result["path"] == "/home/user/notes.txt"
        assert result["amount"] == 5

    def test_long_values_are_truncated(self):
        args = {"content": "x" * 5000}
        result = _sanitize_args(args)
        assert len(result["content"]) < 5000
        assert "5000 chars total" in result["content"]

    def test_token_and_bearer_and_credential_variants_are_redacted(self):
        args = {
            "auth_token": "abc",
            "Authorization": "Bearer xyz",
            "credential": "abc",
        }
        result = _sanitize_args(args)
        assert all(v == "***REDACTED***" for v in result.values())

    def test_never_raises_on_odd_value_types(self):
        args = {"weird": object(), "nested": {"a": 1}}
        result = _sanitize_args(args)  # should not raise
        assert "weird" in result and "nested" in result


class TestFormatRecord:
    def test_format_includes_key_fields(self):
        record = InvocationRecord(
            tool_name="hand.read_file",
            risk_tier="read_only",
            origin="builtin",
            args={"path": "/tmp/a.txt"},
            duration_s=0.0123,
            success=True,
            error_type=None,
        )
        line = format_record(record)
        assert "hand.read_file" in line
        assert "read_only" in line
        assert "success=True" in line
        assert "12.3" in line  # duration_ms

    def test_format_redacts_secrets_in_args(self):
        record = InvocationRecord(
            tool_name="some.tool",
            risk_tier="reversible",
            origin="builtin",
            args={"api_key": "sk-should-not-appear"},
            duration_s=0.0,
            success=True,
        )
        line = format_record(record)
        assert "sk-should-not-appear" not in line
        assert "REDACTED" in line


class TestEndToEndInvocation:
    @pytest.mark.asyncio
    async def test_successful_invocation_is_logged_at_info(self, caplog):
        registry = ToolRegistry()
        install_audit_logging(registry)

        async def _ok(**kwargs):
            return "done"

        registry.register(ToolSpec(
            name="test.ok_tool",
            description="A tool that always succeeds.",
            parameters={"type": "object", "properties": {}},
            fn=_ok,
        ))

        with caplog.at_level(logging.INFO, logger="sam.agent_system.audit"):
            result = await registry.invoke("test.ok_tool")

        assert result == "done"
        assert any("test.ok_tool" in r.message and "success=True" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_failing_invocation_is_logged_at_warning(self, caplog):
        registry = ToolRegistry()
        install_audit_logging(registry)

        async def _fails(**kwargs):
            raise ValueError("boom")

        registry.register(ToolSpec(
            name="test.failing_tool",
            description="A tool that always fails.",
            parameters={"type": "object", "properties": {}},
            fn=_fails,
        ))

        with caplog.at_level(logging.INFO, logger="sam.agent_system.audit"):
            with pytest.raises(ValueError):
                await registry.invoke("test.failing_tool")

        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            "test.failing_tool" in r.message and "success=False" in r.message and "ValueError" in r.message
            for r in warning_records
        )

    @pytest.mark.asyncio
    async def test_secret_args_never_reach_the_log(self, caplog):
        registry = ToolRegistry()
        install_audit_logging(registry)

        async def _echo(**kwargs):
            return "ok"

        registry.register(ToolSpec(
            name="test.echo_tool",
            description="A tool that accepts an api_key argument.",
            parameters={"type": "object", "properties": {"api_key": {"type": "string"}}},
            fn=_echo,
        ))

        with caplog.at_level(logging.INFO, logger="sam.agent_system.audit"):
            await registry.invoke("test.echo_tool", api_key="sk-super-secret")

        full_text = "\n".join(r.message for r in caplog.records)
        assert "sk-super-secret" not in full_text
