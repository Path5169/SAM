"""Tool execution risk-tier policy and interactive approval exceptions."""
from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any


_RISK_ORDER: dict[str, int] = {
    "read_only": 0,
    "reversible": 1,
    "destructive": 2,
    "system_control": 3,
}

_ctx_task_approvals: ContextVar[frozenset[str]] = ContextVar(
    "sam_exec_policy_task_approvals",
    default=frozenset(),
)


class ApprovalRequired(PermissionError):
    """Raised when a tool call requires explicit user approval."""

    def __init__(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        risk_tier: str = "destructive",
        message: str | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.arguments = dict(arguments or {})
        self.kwargs = self.arguments
        self.risk_tier = risk_tier
        super().__init__(
            message or f"Tool '{tool_name}' (risk_tier={risk_tier}) requires approval."
        )


class ExecutionPolicy:
    """Risk-tier execution gate for registered tools."""

    def __init__(
        self,
        *,
        max_autonomous_risk: str = "reversible",
        denied_tools: set[str] | None = None,
        approved_tools: set[str] | None = None,
    ) -> None:
        self.max_autonomous_risk = max_autonomous_risk
        self.denied_tools: set[str] = set(denied_tools or ())
        self.approved_tools: set[str] = set(approved_tools or ())
        # Session-scoped grants are kept apart from ``approved_tools`` (explicit,
        # persistent approvals) so reset_session_approval() cannot wipe those.
        self._session_approved: set[str] = set()
        self._session_allow_all = False

    def approve(self, tool_name: str) -> None:
        self.approved_tools.add(tool_name)

    def revoke(self, tool_name: str) -> None:
        self.approved_tools.discard(tool_name)

    def allow_for_session(self, tool_name: str | None = None) -> None:
        if tool_name is None or tool_name == "*":
            self._session_allow_all = True
        else:
            self._session_approved.add(tool_name)

    def reset_session_approval(self) -> None:
        """Drop every session-scoped grant (allow-all and per-tool).

        Callers: the ``/permissions reset`` command and the autonomy-mode switch
        in the UI bridge. Persistent ``approved_tools`` are left untouched.
        """
        self._session_allow_all = False
        self._session_approved.clear()

    def allow_for_task(self, tool_name: str) -> Token:
        current = set(_ctx_task_approvals.get())
        current.add(tool_name)
        return _ctx_task_approvals.set(frozenset(current))

    @staticmethod
    def reset_task_approval(token: Token) -> None:
        _ctx_task_approvals.reset(token)

    def authorize(self, spec: Any, kwargs: dict[str, Any] | None = None) -> None:
        name = getattr(spec, "name", str(spec))
        tier = getattr(spec, "risk_tier", "destructive")
        if name in self.denied_tools:
            raise PermissionError(f"Tool '{name}' is denied by execution policy.")
        task_approved = _ctx_task_approvals.get()
        if (
            self._session_allow_all
            or name in self.approved_tools
            or name in self._session_approved
            or name in task_approved
            or "*" in task_approved
        ):
            return
        max_level = _RISK_ORDER.get(self.max_autonomous_risk, 1)
        tool_level = _RISK_ORDER.get(tier, 2)
        if tool_level > max_level:
            raise ApprovalRequired(name, kwargs or {}, tier)
