"""security/permission_engine.py

Unified Permission Engine (Layer 6 Security & Deterministic Boundary Enforcement)

The single authoritative gatekeeper for all tool, command, and filesystem access.
The LLM is NEVER the security authority; this deterministic engine enforces policy.

Four Capability Tiers:
  - Tier 1 (Routine): Read files, inspect code, run safe tests -> Autonomous
  - Tier 2 (Productive): Create/edit files in authorized workspace -> Autonomous within limits
  - Tier 3 (Consequential): Delete files, modify system config, shell execution -> Requires explicit approval
  - Tier 4 (Restricted): Credentials, system32, SAM secrets -> Denied unconditionally
"""
from __future__ import annotations

import logging
import re
import time
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

_ctx_task_approvals: ContextVar[frozenset[tuple[str | None, str]]] = ContextVar(
    "sam_perm_engine_task_approvals", default=frozenset()
)

from agent_system.execution_policy import ApprovalRequired
from agent_system.workspace_policy import WorkspacePolicy, WorkspacePolicyError, default_policy
from security.redaction import redact_structure

_log = logging.getLogger("sam.security.permission_engine")


class CapabilityTier(str, Enum):
    ROUTINE = "routine"              # Tier 1
    PRODUCTIVE = "productive"        # Tier 2
    CONSEQUENTIAL = "consequential"  # Tier 3
    RESTRICTED = "restricted"        # Tier 4


class AutonomyMode(str, Enum):
    REVIEW = "review"   # Only Tier 1 (read-only) autonomous; Tier 2 & 3 require approval
    AUTO = "auto"       # Tier 1 & 2 autonomous; Tier 3 requires approval (default)
    TURBO = "turbo"     # Tier 1, 2 & 3 auto-approved; Tier 4 remains blocked unconditionally


class DataTrustLevel(str, Enum):
    SYSTEM = "system"
    USER = "user"
    APPROVED_PROJECT = "approved_project"
    OBSERVATION = "observation"
    AI_GENERATED = "ai_generated"
    UNTRUSTED_EXTERNAL = "untrusted_external"


class PolicyDecisionOutcome(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


@dataclass(frozen=True)
class PolicyDecision:
    outcome: PolicyDecisionOutcome
    tier: CapabilityTier
    tool_name: str
    reason: str
    project_id: str | None = None
    trust_level: DataTrustLevel = DataTrustLevel.USER
    timestamp: float = field(default_factory=time.time)


@dataclass
class ProjectPermissionProfile:
    """Scoped permissions for a single project; never leaks to other projects."""
    project_id: str
    root_paths: tuple[Path, ...] = field(default_factory=tuple)
    autonomy_mode: AutonomyMode = AutonomyMode.AUTO
    allow_local_git_commits: bool = False
    allow_venv_installs: bool = False
    allow_process_spawn: bool = True
    allowed_tools: set[str] = field(default_factory=set)

    def contains_path(self, candidate: str | Path) -> bool:
        if not self.root_paths:
            return True
        try:
            resolved = Path(candidate).expanduser().resolve()
        except Exception:
            return False
        return any(
            resolved == root.resolve() or root.resolve() in resolved.parents
            for root in self.root_paths
        )


# Dangerous shell commands blocked unconditionally (Tier 4)
_DANGEROUS_COMMANDS = (
    re.compile(r"\bformat\s+[a-z]:", re.I),
    re.compile(r"\brmdir\s+/[sS]", re.I),
    re.compile(r"\bdel\s+(?:/[a-z]\s+)*[a-z]:\\", re.I),
    re.compile(r"\brm\s+-rf?\s+[/~]", re.I),
    re.compile(r"\b(shutdown|reboot)\b", re.I),
    re.compile(r"\b(mimikatz|procdump|reg\s+save\s+hklm)\b", re.I),
)


@dataclass
class PermissionEngine:
    """The authoritative security engine for SAM execution."""

    workspace_policy: WorkspacePolicy = field(default_factory=default_policy)
    autonomous_ceiling: CapabilityTier = CapabilityTier.PRODUCTIVE
    autonomy_mode: AutonomyMode = AutonomyMode.AUTO
    emergency_stopped: bool = False
    approved_for_session: set[str] = field(default_factory=set)
    approved_params: dict[str, set[str]] = field(default_factory=dict)
    session_grant_all: set[str] = field(default_factory=set)
    approved_for_task: set[str] = field(default_factory=set)
    task_approved_tools: set[str] = field(default_factory=set)
    project_profiles: dict[str, ProjectPermissionProfile] = field(default_factory=dict)
    decision_log: list[dict[str, Any]] = field(default_factory=list)

    def register_project_profile(self, profile: ProjectPermissionProfile) -> None:
        """Register or update a project-scoped permission profile."""
        self.project_profiles[profile.project_id] = profile
        _log.info("Registered project permission profile: %s (mode=%s)", profile.project_id, profile.autonomy_mode.value)

    def _record_decision(self, decision: PolicyDecision, kwargs: dict[str, Any]) -> PolicyDecision:
        entry = {
            "timestamp": decision.timestamp,
            "outcome": decision.outcome.value,
            "tier": decision.tier.value,
            "tool": decision.tool_name,
            "project_id": decision.project_id,
            "trust_level": decision.trust_level.value,
            "reason": decision.reason,
            "kwargs": redact_structure({k: str(v)[:120] for k, v in kwargs.items()}),
        }
        self.decision_log.append(entry)
        if len(self.decision_log) > 500:
            self.decision_log = self.decision_log[-500:]
        return decision

    def set_autonomy_mode(self, mode: str | AutonomyMode) -> AutonomyMode:
        """Switch between Review, Auto, and Turbo autonomy modes."""
        resolved = mode if isinstance(mode, AutonomyMode) else AutonomyMode(str(mode).strip().lower())
        self.autonomy_mode = resolved
        if resolved == AutonomyMode.REVIEW:
            self.autonomous_ceiling = CapabilityTier.ROUTINE
        elif resolved == AutonomyMode.AUTO:
            self.autonomous_ceiling = CapabilityTier.PRODUCTIVE
        else:
            self.autonomous_ceiling = CapabilityTier.CONSEQUENTIAL
        _log.info("Autonomy mode set to %s (ceiling=%s)", resolved.value, self.autonomous_ceiling.value)
        return resolved

    def emergency_stop(self) -> None:
        """Immediately prevent all further tool execution."""
        self.emergency_stopped = True
        _log.critical("EMERGENCY STOP ENGAGED: All tool execution halted")

    def resume_normal_operation(self) -> None:
        self.emergency_stopped = False
        _log.info("Emergency stop disengaged; resuming normal operation")

    def classify_tool_call(self, spec: Any, kwargs: dict[str, Any]) -> CapabilityTier:
        """Determine the capability tier of a tool invocation."""
        name = getattr(spec, "name", str(spec))
        risk_tier = getattr(spec, "risk_tier", "reversible")
        lower_name = name.lower()

        # 1. Command validation first: a dangerous command is RESTRICTED even
        # when the tool also takes a path argument.
        tokens = set(re.split(r"[._-]+", lower_name))
        is_cmd_tool = (
            any(w in lower_name for w in ("execute_command", "run_command", "terminal", "shell", "bash", "powershell"))
            or bool(tokens & {"cmd", "exec", "cli"})
            or risk_tier == "system_control"
            or any(k in kwargs for k in ("command", "cmd", "script"))
        )
        cmd_tier: CapabilityTier | None = None
        if is_cmd_tool:
            for k in ("command", "cmd", "script", "code"):
                val = kwargs.get(k)
                if isinstance(val, str) and val.strip():
                    for pattern in _DANGEROUS_COMMANDS:
                        if pattern.search(val.strip()):
                            _log.critical("Blocked dangerous command in tool %s: %s", name, val)
                            return CapabilityTier.RESTRICTED
            cmd_tier = CapabilityTier.CONSEQUENTIAL

        # 2. Path checking for every path-like argument
        path_keys = (
            "path", "file_path", "filepath", "filename", "output_dir", "directory", "dir_path",
            "source", "destination", "src", "dest", "target_path", "target_dir", "root", "folder",
        )
        path_args = [kwargs[k] for k in path_keys if isinstance(kwargs.get(k), str) and kwargs.get(k)]
        if path_args:
            write_markers = (
                "write", "delete", "create", "append", "remove", "modify", "generate",
                "move", "copy", "rename", "save", "edit", "mkdir", "rmdir", "unlink",
                "patch", "replace", "upload", "extract", "compress", "download",
            )
            delete_markers = ("delete", "remove", "unlink", "rmdir", "purge", "destroy", "truncate", "wipe")
            is_delete = any(w in lower_name for w in delete_markers)
            is_write = is_delete or any(w in lower_name for w in write_markers)
            for path_arg in path_args:
                try:
                    self.workspace_policy.check(path_arg, write=is_write)
                except WorkspacePolicyError as exc:
                    _log.warning("Tool %s touched restricted path: %s", name, exc)
                    return CapabilityTier.RESTRICTED
            if cmd_tier is not None:
                return cmd_tier
            if is_delete:
                return CapabilityTier.CONSEQUENTIAL
            if is_write:
                return CapabilityTier.PRODUCTIVE
            return CapabilityTier.ROUTINE

        if cmd_tier is not None:
            return cmd_tier

        # 3. External communication & permission-granting tools
        if any(p in lower_name for p in (
            "email.send", "gmail.send", "calendar.create_event", "calendar.delete_event",
            "drive.upload_file", "social.publish", "social.post", "grant_permission", "oauth.grant",
        )):
            return CapabilityTier.CONSEQUENTIAL
        if any(p in lower_name for p in ("email.draft", "gmail.draft", "gmail.create_draft")):
            return CapabilityTier.PRODUCTIVE

        # 4. Categorize by risk tier
        if risk_tier == "read_only":
            return CapabilityTier.ROUTINE
        elif risk_tier == "reversible":
            return CapabilityTier.PRODUCTIVE
        elif risk_tier in ("destructive", "system_control"):
            return CapabilityTier.CONSEQUENTIAL
        else:
            return CapabilityTier.RESTRICTED

    def evaluate(
        self,
        spec: Any,
        kwargs: dict[str, Any],
        *,
        project_id: str | None = None,
        trust_level: DataTrustLevel = DataTrustLevel.USER,
        task_id: str | None = None,
        params_hash: str | None = None,
    ) -> PolicyDecision:
        """Deterministically evaluate an action into ALLOW, DENY, or REQUIRE_APPROVAL."""
        name = getattr(spec, "name", str(spec))
        if self.emergency_stopped:
            return self._record_decision(
                PolicyDecision(
                    outcome=PolicyDecisionOutcome.DENY,
                    tier=CapabilityTier.RESTRICTED,
                    tool_name=name,
                    reason="Emergency Stop is active",
                    project_id=project_id,
                    trust_level=trust_level,
                ),
                kwargs,
            )

        tier = self.classify_tool_call(spec, kwargs)
        if tier == CapabilityTier.RESTRICTED:
            return self._record_decision(
                PolicyDecision(
                    outcome=PolicyDecisionOutcome.DENY,
                    tier=tier,
                    tool_name=name,
                    reason=f"Tool '{name}' is RESTRICTED and blocked unconditionally",
                    project_id=project_id,
                    trust_level=trust_level,
                ),
                kwargs,
            )

        profile = self.project_profiles.get(project_id) if project_id else None
        if profile is not None:
            path_arg = next(
                (kwargs[k] for k in ("path", "file_path", "filepath", "filename", "output_dir", "directory", "dir_path") if k in kwargs),
                None,
            )
            if path_arg and isinstance(path_arg, str) and not profile.contains_path(path_arg):
                return self._record_decision(
                    PolicyDecision(
                        outcome=PolicyDecisionOutcome.REQUIRE_APPROVAL,
                        tier=CapabilityTier.CONSEQUENTIAL,
                        tool_name=name,
                        reason=f"Target '{path_arg}' is outside project '{project_id}' workspace",
                        project_id=project_id,
                        trust_level=trust_level,
                    ),
                    kwargs,
                )

        # Prompt-injection / untrusted-data isolation: external or unvalidated content
        # can never silently trigger state-changing or consequential tools.
        if trust_level in (DataTrustLevel.UNTRUSTED_EXTERNAL, DataTrustLevel.OBSERVATION) and tier != CapabilityTier.ROUTINE:
            return self._record_decision(
                PolicyDecision(
                    outcome=PolicyDecisionOutcome.REQUIRE_APPROVAL,
                    tier=tier,
                    tool_name=name,
                    reason=f"Action originated from {trust_level.value} data; explicit approval required",
                    project_id=project_id,
                    trust_level=trust_level,
                ),
                kwargs,
            )

        if tier == CapabilityTier.ROUTINE:
            return self._record_decision(
                PolicyDecision(
                    outcome=PolicyDecisionOutcome.ALLOW,
                    tier=tier,
                    tool_name=name,
                    reason="Routine read-only capability",
                    project_id=project_id,
                    trust_level=trust_level,
                ),
                kwargs,
            )

        effective_mode = profile.autonomy_mode if profile is not None else self.autonomy_mode
        ctx_grants = _ctx_task_approvals.get()
        has_ctx_grant = any(
            (task_id is None or g_tid is None or g_tid == task_id) and g_tool == name
            for g_tid, g_tool in ctx_grants
        )
        has_grant = (
            self._session_grant_matches(name, params_hash)
            or (task_id is None and name in self.task_approved_tools)
            or has_ctx_grant
            or (profile is not None and name in profile.allowed_tools)
        )

        if tier == CapabilityTier.PRODUCTIVE:
            if effective_mode in (AutonomyMode.AUTO, AutonomyMode.TURBO) or has_grant:
                return self._record_decision(
                    PolicyDecision(
                        outcome=PolicyDecisionOutcome.ALLOW,
                        tier=tier,
                        tool_name=name,
                        reason=f"Productive capability allowed (mode={effective_mode.value})",
                        project_id=project_id,
                        trust_level=trust_level,
                    ),
                    kwargs,
                )
            return self._record_decision(
                PolicyDecision(
                    outcome=PolicyDecisionOutcome.REQUIRE_APPROVAL,
                    tier=tier,
                    tool_name=name,
                    reason=f"Productive capability requires approval in {effective_mode.value} mode",
                    project_id=project_id,
                    trust_level=trust_level,
                ),
                kwargs,
            )

        # CapabilityTier.CONSEQUENTIAL
        if effective_mode == AutonomyMode.TURBO or has_grant:
            return self._record_decision(
                PolicyDecision(
                    outcome=PolicyDecisionOutcome.ALLOW,
                    tier=tier,
                    tool_name=name,
                    reason="Consequential capability explicitly granted or turbo mode",
                    project_id=project_id,
                    trust_level=trust_level,
                ),
                kwargs,
            )
        return self._record_decision(
            PolicyDecision(
                outcome=PolicyDecisionOutcome.REQUIRE_APPROVAL,
                tier=tier,
                tool_name=name,
                reason="Consequential capability requires explicit approval",
                project_id=project_id,
                trust_level=trust_level,
            ),
            kwargs,
        )

    def authorize(
        self,
        spec: Any,
        kwargs: dict[str, Any],
        *,
        project_id: str | None = None,
        trust_level: DataTrustLevel = DataTrustLevel.USER,
        task_id: str | None = None,
        params_hash: str | None = None,
    ) -> PolicyDecision:
        """The pre-execution check installed on ToolRegistry.set_authorizer().

        Raises PermissionError on DENY, or ApprovalRequired on REQUIRE_APPROVAL.
        """
        decision = self.evaluate(
            spec,
            kwargs,
            project_id=project_id,
            trust_level=trust_level,
            task_id=task_id,
            params_hash=params_hash,
        )
        if decision.outcome == PolicyDecisionOutcome.DENY:
            raise PermissionError(decision.reason)
        if decision.outcome == PolicyDecisionOutcome.REQUIRE_APPROVAL:
            raise ApprovalRequired(
                decision.tool_name,
                kwargs,
                getattr(spec, "risk_tier", decision.tier.value),
            )
        return decision

    def allow_for_task(self, tool_name: str, *, task_id: str | None = None) -> Token:
        """Grant task-scoped approval in the current async ContextVar only (concurrency-safe)."""
        if not tool_name or tool_name.strip() in {"*", "all"}:
            raise ValueError(f"Wildcard or empty tool approval is strictly forbidden: '{tool_name}'")
        current = set(_ctx_task_approvals.get())
        current.add((task_id, tool_name.strip()))
        return _ctx_task_approvals.set(frozenset(current))

    @staticmethod
    def reset_task_approval(token: Token) -> None:
        _ctx_task_approvals.reset(token)

    def grant_task_approval(self, tool_name: str) -> None:
        """Grant task-scoped approval for an exact registered tool. Wildcards are forbidden."""
        if not tool_name or tool_name.strip() in {"*", "all"}:
            raise ValueError(f"Wildcard or empty tool approval is strictly forbidden: '{tool_name}'")
        self.task_approved_tools.add(tool_name.strip())

    def _session_grant_matches(self, tool_name: str, params_hash: str | None = None) -> bool:
        if tool_name in self.session_grant_all:
            return True
        if params_hash and params_hash in self.approved_params.get(tool_name, set()):
            return True
        return False

    def grant_session_approval(self, tool_name: str, params_hash: str | None = None) -> None:
        """Grant a session approval. With params_hash, only those exact arguments are allowed."""
        if params_hash:
            self.approved_params.setdefault(tool_name, set()).add(params_hash)
        else:
            self.approved_for_session.add(tool_name)
            self.session_grant_all.add(tool_name)

    def revoke_session_approvals(self) -> None:
        """Clear only session-scoped grants ("always allow"); task grants are kept."""
        self.approved_for_session.clear()
        self.approved_params.clear()
        self.session_grant_all.clear()

    def revoke_approvals(self) -> None:
        self.approved_for_session.clear()
        self.approved_params.clear()
        self.session_grant_all.clear()
        self.task_approved_tools.clear()
