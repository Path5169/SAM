"""Per-turn async ContextVars for conversation history and progress callbacks."""
from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any, Callable

_recent_turns_var: ContextVar[tuple[tuple[str, str], ...]] = ContextVar(
    "sam_recent_turns",
    default=(),
)
_progress_cb_var: ContextVar[Callable[[dict[str, Any]], Any] | None] = ContextVar(
    "sam_progress_callback",
    default=None,
)


def set_recent_turns(turns: tuple[tuple[str, str], ...] | list[tuple[str, str]]) -> Token:
    return _recent_turns_var.set(tuple(turns))


def reset_recent_turns(token: Token) -> None:
    _recent_turns_var.reset(token)


def get_recent_turns() -> tuple[tuple[str, str], ...]:
    return _recent_turns_var.get()


recent_turns = get_recent_turns


def set_progress_callback(cb: Callable[[dict[str, Any]], Any] | None) -> Token:
    return _progress_cb_var.set(cb)


def reset_progress_callback(token: Token) -> None:
    _progress_cb_var.reset(token)


def get_progress_callback() -> Callable[[dict[str, Any]], Any] | None:
    return _progress_cb_var.get()
