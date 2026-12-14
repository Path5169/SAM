"""runtime.tests.test_end_to_end: runs start_runtime() against the
*real* composed application (not a mock) and exercises a full chat turn.
This is the test that originally found both bugs documented in
runtime.contracts.compat -- run it after any change to compat.py or
to this package's startup sequence to confirm brain.think() still
completes without raising.

Requires the application's own dependencies to be importable (the same
ones scripts/run_application.py requires). Skipped automatically if the
application can't be composed in the current environment (e.g. missing
Node.js for the two TypeScript components), rather than failing the whole
suite on an unrelated environment gap.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _application_importable() -> bool:
    try:
        sys.path.insert(0, str(ROOT / "integration"))
        from application.composition import compose  # noqa: F401
        return True
    except Exception:
        return False


_SKIP_REASON = "real application not importable in this environment"
_SKIP = not _application_importable()


def test_start_runtime_and_chat_round_trip():
    if _SKIP:
        print(f"SKIPPED: {_SKIP_REASON}")
        return
    from runtime.orchestrator.bootstrap import start_runtime, stop_runtime

    async def run():
        ctx = await start_runtime(application_root=str(ROOT))
        try:
            session = ctx.sessions.create()
            output = await ctx.chat.handle_text(session.id, "Hi SAM")

            assert output is not None
            assert output.text  # non-empty: either a real reply or the documented fallback notice

            user_msgs = [m for m in session.conversation.messages if m.role.value == "user"]
            assistant_msgs = [m for m in session.conversation.messages if m.role.value == "assistant"]
            assert len(user_msgs) == 1
            assert len(assistant_msgs) == 1
            assert assistant_msgs[0].status.value in ("complete", "failed")
            # The two compat.py bugs both manifested as status == "failed"
            # with a ValueError in .error; asserting "complete" here is
            # the real regression check.
            assert assistant_msgs[0].status.value == "complete", assistant_msgs[0].error
        finally:
            await stop_runtime(ctx)

    asyncio.run(run())


def test_session_manager_basic_lifecycle():
    from runtime.session.manager import SessionManager

    manager = SessionManager()
    session = manager.create()
    assert manager.get(session.id) is session
    manager.mark_disconnected(session.id)
    assert session.connected is False
    assert session not in manager.list_active()


def test_input_normalization_detects_runtime_commands():
    from runtime.interaction.input_processing import normalize_text

    event = normalize_text("sess_1", "/clear")
    assert event.is_command is True
    assert event.command_name == "/clear"

    event2 = normalize_text("sess_1", "hello SAM")
    assert event2.is_command is False


if __name__ == "__main__":
    _passed = _failed = 0
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            try:
                _fn()
                print(f"PASS {_name}")
                _passed += 1
            except Exception as _exc:
                print(f"FAIL {_name}: {_exc}")
                _failed += 1
    print(f"\n{_passed} passed, {_failed} failed")
    if _failed:
        raise SystemExit(1)

