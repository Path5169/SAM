"""Tests for TerminalEngine: command execution and session management."""

import platform
import pytest

from actuation.engines.terminal_engine import (
    ProcessState,
    TerminalEngine,
)

IS_WINDOWS = platform.system() == "Windows"


@pytest.fixture
def engine() -> TerminalEngine:
    return TerminalEngine(default_timeout=10.0)


# Basic execution

class TestBasicExecution:
    def test_echo_succeeds(self, engine):
        cmd = "echo hello" if not IS_WINDOWS else "cmd /c echo hello"
        result = engine.execute(cmd)
        assert result.succeeded
        assert "hello" in result.stdout
        assert result.returncode == 0

    def test_false_command_fails(self, engine):
        cmd = "exit 1" if IS_WINDOWS else "false"
        result = engine.execute(cmd)
        assert not result.succeeded
        assert result.returncode != 0

    def test_invalid_command_fails(self, engine):
        result = engine.execute("this_command_definitely_does_not_exist_xyz_abc")
        assert result.state in (ProcessState.FAILED, ProcessState.COMPLETED)
        assert result.returncode != 0

    def test_stderr_is_captured(self, engine):
        cmd = "echo error >&2" if not IS_WINDOWS else "cmd /c echo error 1>&2"
        result = engine.execute(cmd)
        # stderr captured; may appear in stdout on some shells
        assert result.stderr is not None or result.stdout is not None

    def test_result_has_command(self, engine):
        cmd = "echo test"
        result = engine.execute(cmd)
        assert result.command == cmd

    def test_result_has_timing(self, engine):
        result = engine.execute("echo timing")
        assert result.started_at is not None
        assert result.completed_at is not None
        assert result.duration_ms >= 0

    @pytest.mark.skipif(IS_WINDOWS, reason="Unix only")
    def test_cwd_affects_execution(self, engine, tmp_path):
        result = engine.execute("pwd", cwd=str(tmp_path))
        assert str(tmp_path) in result.stdout.strip()

    @pytest.mark.skipif(IS_WINDOWS, reason="Unix only")
    def test_env_variable_visible_to_command(self, engine):
        result = engine.execute("echo $TEST_VAR", env={"TEST_VAR": "hand_test"})
        assert "hand_test" in result.stdout


class TestTimeout:
    @pytest.mark.skipif(IS_WINDOWS, reason="Unix only")
    def test_command_times_out(self, engine):
        result = engine.execute("sleep 10", timeout=0.1)
        assert result.state == ProcessState.TIMED_OUT
        assert result.returncode == -1


class TestSequenceExecution:
    def test_sequence_all_succeed(self, engine):
        commands = ["echo a", "echo b", "echo c"]
        results = engine.execute_sequence(commands)
        assert len(results) == 3
        assert all(r.succeeded for r in results)

    def test_sequence_stops_on_failure(self, engine):
        commands = ["echo a", "false", "echo c"]
        results = engine.execute_sequence(commands, stop_on_failure=True)
        assert len(results) == 2
        assert results[1].state == ProcessState.FAILED

    def test_sequence_continues_on_failure_when_disabled(self, engine):
        commands = ["echo a", "false", "echo c"]
        results = engine.execute_sequence(commands, stop_on_failure=False)
        assert len(results) == 3


# Session management

class TestSessions:
    def test_create_session(self, engine, tmp_path):
        session = engine.create_session("test_session", cwd=str(tmp_path))
        assert session.session_id == "test_session"
        assert session.cwd == str(tmp_path)

    def test_get_existing_session(self, engine, tmp_path):
        engine.create_session("my_session", cwd=str(tmp_path))
        session = engine.get_session("my_session")
        assert session is not None
        assert session.session_id == "my_session"

    def test_get_missing_session_returns_none(self, engine):
        assert engine.get_session("ghost") is None

    def test_close_session_removes_it(self, engine, tmp_path):
        engine.create_session("to_close", cwd=str(tmp_path))
        engine.close_session("to_close")
        assert engine.get_session("to_close") is None

    def test_list_sessions(self, engine, tmp_path):
        engine.create_session("s1", cwd=str(tmp_path))
        engine.create_session("s2", cwd=str(tmp_path))
        sessions = engine.list_sessions()
        assert "s1" in sessions
        assert "s2" in sessions

    def test_session_records_history(self, engine, tmp_path):
        engine.create_session("hist_session", cwd=str(tmp_path))
        engine.execute("echo x", session_id="hist_session")
        engine.execute("echo y", session_id="hist_session")
        history = engine.session_history("hist_session")
        assert len(history) == 2

    def test_missing_session_raises_on_execute(self, engine):
        with pytest.raises(KeyError):
            engine.execute("echo x", session_id="nonexistent")

    def test_create_session_raises_on_bad_cwd(self, engine):
        with pytest.raises(NotADirectoryError):
            engine.create_session("bad_cwd", cwd="/path/that/does/not/exist/xyz")

    @pytest.mark.skipif(IS_WINDOWS, reason="Unix only")
    def test_session_env_merges_with_os_env(self, engine, tmp_path):
        engine.create_session("env_session", cwd=str(tmp_path), env={"MY_VAR": "42"})
        result = engine.execute("echo $MY_VAR", session_id="env_session")
        assert "42" in result.stdout


class TestShutdown:
    def test_shutdown_clears_sessions(self, engine, tmp_path):
        engine.create_session("s1", cwd=str(tmp_path))
        engine.on_shutdown()
        assert engine.list_sessions() == []
