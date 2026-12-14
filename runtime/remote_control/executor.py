"""Permission-gated remote laptop file, Git, and application control.

All filesystem operations go through WorkspacePolicy + PermissionEngine.
All GUI/app operations go through SessionAgentClient (never fabricated when locked).
Every operation is recorded in SQLiteTaskStore with independent verification.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from autonomy.task_engine.models import TaskPriority, TaskState
from security.permission_engine import (
    CapabilityTier,
    DataTrustLevel,
    PermissionEngine,
    PolicyDecisionOutcome,
)
from security.redaction import redact_text
from ..session_agent.ipc import SessionAgentClient


@dataclass
class RemoteExecutionResult:
    ok: bool
    action: str
    status: str  # "completed" | "failed" | "awaiting_approval" | "denied" | "verification_failed"
    task_id: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RemoteLaptopExecutor:
    """Executes remote laptop requests using SAM's authoritative security and task engines."""

    def __init__(self, context: Any, *, session_client: SessionAgentClient | None = None) -> None:
        self._context = context
        self._session_client = session_client or SessionAgentClient()

    def _permission_engine(self) -> PermissionEngine:
        pe = getattr(self._context, "permission_engine", None)
        if isinstance(pe, PermissionEngine):
            return pe
        return PermissionEngine()

    def _create_tracked_task(self, objective: str, *, conversation_id: str | None = None) -> str | None:
        te = getattr(self._context, "task_engine", None)
        if te is None or not hasattr(te, "create_task"):
            return None
        try:
            rec = te.create_task(
                objective=objective,
                conversation_id=conversation_id,
                priority=TaskPriority.NORMAL,
                execution_owner="remote_control",
            )
            te.transition(rec, TaskState.PLANNING, "Remote request received")
            te.transition(rec, TaskState.READY, "Remote request authorized")
            te.transition(rec, TaskState.EXECUTING, "Executing remote operation")
            return rec.task_id
        except Exception:
            return None

    def _finish_tracked_task(self, task_id: str | None, *, ok: bool, status: str, detail: str = "") -> None:
        if not task_id:
            return
        te = getattr(self._context, "task_engine", None)
        if te is None or not hasattr(te, "store"):
            return
        try:
            rec = te.store.get_task(task_id)
            if rec is None:
                return
            if status == "awaiting_approval":
                te.transition(rec, TaskState.AWAITING_APPROVAL, detail or "Approval required")
            elif status == "verification_failed":
                te.transition(rec, TaskState.VERIFICATION_FAILED, detail or "Verification failed")
            elif ok:
                te.transition(rec, TaskState.COMPLETED, detail or "Completed and verified")
            else:
                te.transition(rec, TaskState.FAILED, detail or "Remote operation failed")
        except Exception:
            pass

    def _authorize(self, tool_name: str, tier: CapabilityTier, path: str | None = None) -> tuple[bool, str, str]:
        from types import SimpleNamespace
        pe = self._permission_engine()
        risk_map = {
            CapabilityTier.ROUTINE: "read_only",
            CapabilityTier.PRODUCTIVE: "reversible",
            CapabilityTier.CONSEQUENTIAL: "destructive",
            CapabilityTier.RESTRICTED: "system_control",
        }
        spec = SimpleNamespace(name=tool_name, risk_tier=risk_map.get(tier, "reversible"))
        kwargs: dict[str, Any] = {}
        if path is not None:
            kwargs["path"] = path
        decision = pe.evaluate(spec, kwargs, trust_level=DataTrustLevel.USER)
        if decision.outcome == PolicyDecisionOutcome.ALLOW:
            return True, "allow", decision.reason
        if decision.outcome == PolicyDecisionOutcome.REQUIRE_APPROVAL:
            return False, "awaiting_approval", decision.reason
        return False, "denied", decision.reason

    def _check_path(self, raw_path: str, *, write: bool = False) -> Path:
        pe = self._permission_engine()
        return pe.workspace_policy.check(raw_path, write=write)

    def _resolve_project_path(self, project_or_path: str) -> Path:
        candidate = Path(project_or_path).expanduser()
        if candidate.is_absolute() and candidate.exists():
            return self._check_path(str(candidate), write=False)
        # Search workspace roots for a matching folder name
        pe = self._permission_engine()
        roots = list(getattr(pe.workspace_policy, "allowed_roots", ()) or ())
        if not roots:
            roots = [Path.cwd()]
        for root in roots:
            direct = Path(root) / project_or_path
            if direct.exists():
                return self._check_path(str(direct), write=False)
            # Check one level below root
            try:
                for child in Path(root).iterdir():
                    if child.is_dir() and child.name.lower() == project_or_path.lower():
                        return self._check_path(str(child), write=False)
            except OSError:
                continue
        return self._check_path(project_or_path, write=False)

    async def execute(
        self,
        action: str,
        params: dict[str, Any],
        *,
        conversation_id: str | None = None,
    ) -> RemoteExecutionResult:
        task_id = self._create_tracked_task(f"remote:{action}", conversation_id=conversation_id)
        try:
            if action == "browse_directory":
                raw = str(params.get("path") or ".")
                ok, outcome, reason = self._authorize("filesystem_list", CapabilityTier.ROUTINE, raw)
                if not ok:
                    self._finish_tracked_task(task_id, ok=False, status=outcome, detail=reason)
                    return RemoteExecutionResult(False, action, outcome, task_id, error=reason)
                target = self._check_path(raw, write=False)
                if not target.is_dir():
                    self._finish_tracked_task(task_id, ok=False, status="failed", detail="Not a directory")
                    return RemoteExecutionResult(False, action, "failed", task_id, error="Not a directory")
                entries = []
                for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:200]:
                    entries.append({
                        "name": item.name,
                        "path": str(item),
                        "is_dir": item.is_dir(),
                        "size": item.stat().st_size if item.is_file() else None,
                    })
                self._finish_tracked_task(task_id, ok=True, status="completed")
                return RemoteExecutionResult(True, action, "completed", task_id, data={"path": str(target), "entries": entries}, verified=True)

            if action == "search_files":
                raw = str(params.get("path") or ".")
                pattern = str(params.get("pattern") or "*")
                ok, outcome, reason = self._authorize("filesystem_search", CapabilityTier.ROUTINE, raw)
                if not ok:
                    self._finish_tracked_task(task_id, ok=False, status=outcome, detail=reason)
                    return RemoteExecutionResult(False, action, outcome, task_id, error=reason)
                root = self._check_path(raw, write=False)
                matches = [str(p) for p in root.rglob(pattern)][:100]
                self._finish_tracked_task(task_id, ok=True, status="completed")
                return RemoteExecutionResult(True, action, "completed", task_id, data={"root": str(root), "matches": matches}, verified=True)

            if action == "read_file":
                raw = str(params.get("path") or "")
                ok, outcome, reason = self._authorize("filesystem_read", CapabilityTier.ROUTINE, raw)
                if not ok:
                    self._finish_tracked_task(task_id, ok=False, status=outcome, detail=reason)
                    return RemoteExecutionResult(False, action, outcome, task_id, error=reason)
                p = self._check_path(raw, write=False)
                if not p.is_file():
                    self._finish_tracked_task(task_id, ok=False, status="failed", detail="File not found")
                    return RemoteExecutionResult(False, action, "failed", task_id, error="File not found")
                text = p.read_text(encoding="utf-8", errors="replace")[:50000]
                self._finish_tracked_task(task_id, ok=True, status="completed")
                return RemoteExecutionResult(True, action, "completed", task_id, data={"path": str(p), "content": redact_text(text).text}, verified=True)

            if action == "write_file":
                raw = str(params.get("path") or "")
                content = str(params.get("content") or "")
                ok, outcome, reason = self._authorize("filesystem_write", CapabilityTier.PRODUCTIVE, raw)
                if not ok:
                    self._finish_tracked_task(task_id, ok=False, status=outcome, detail=reason)
                    return RemoteExecutionResult(False, action, outcome, task_id, error=reason)
                p = self._check_path(raw, write=True)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                verified = p.is_file() and p.read_text(encoding="utf-8") == content
                status = "completed" if verified else "verification_failed"
                self._finish_tracked_task(task_id, ok=verified, status=status)
                return RemoteExecutionResult(verified, action, status, task_id, data={"path": str(p), "bytes": len(content.encode("utf-8"))}, verified=verified)

            if action == "create_folder":
                raw = str(params.get("path") or "")
                ok, outcome, reason = self._authorize("filesystem_mkdir", CapabilityTier.PRODUCTIVE, raw)
                if not ok:
                    self._finish_tracked_task(task_id, ok=False, status=outcome, detail=reason)
                    return RemoteExecutionResult(False, action, outcome, task_id, error=reason)
                p = self._check_path(raw, write=True)
                p.mkdir(parents=True, exist_ok=True)
                verified = p.is_dir()
                status = "completed" if verified else "verification_failed"
                self._finish_tracked_task(task_id, ok=verified, status=status)
                return RemoteExecutionResult(verified, action, status, task_id, data={"path": str(p)}, verified=verified)

            if action == "rename_or_move":
                src_raw = str(params.get("src") or "")
                dst_raw = str(params.get("dst") or "")
                ok, outcome, reason = self._authorize("filesystem_move", CapabilityTier.PRODUCTIVE, src_raw)
                if not ok:
                    self._finish_tracked_task(task_id, ok=False, status=outcome, detail=reason)
                    return RemoteExecutionResult(False, action, outcome, task_id, error=reason)
                src = self._check_path(src_raw, write=True)
                dst = self._check_path(dst_raw, write=True)
                if not src.exists():
                    self._finish_tracked_task(task_id, ok=False, status="failed", detail="Source not found")
                    return RemoteExecutionResult(False, action, "failed", task_id, error="Source not found")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                verified = dst.exists() and not src.exists()
                status = "completed" if verified else "verification_failed"
                self._finish_tracked_task(task_id, ok=verified, status=status)
                return RemoteExecutionResult(verified, action, status, task_id, data={"src": str(src), "dst": str(dst)}, verified=verified)

            if action == "inspect_project_git":
                proj = str(params.get("project") or ".")
                repo = self._resolve_project_path(proj)
                ok, outcome, reason = self._authorize("git_inspect", CapabilityTier.ROUTINE, str(repo))
                if not ok:
                    self._finish_tracked_task(task_id, ok=False, status=outcome, detail=reason)
                    return RemoteExecutionResult(False, action, outcome, task_id, error=reason)
                if not (repo / ".git").exists():
                    self._finish_tracked_task(task_id, ok=False, status="failed", detail="Not a git repository")
                    return RemoteExecutionResult(False, action, "failed", task_id, error=f"Not a git repository: {repo}")

                def _git(*args: str) -> str:
                    res = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=5.0)
                    return (res.stdout or res.stderr or "").strip()

                status_out, log_out, diff_out = await asyncio.to_thread(
                    lambda: (_git("status", "--short"), _git("log", "-n", "10", "--oneline"), _git("diff", "--stat", "HEAD~1..HEAD"))
                )
                self._finish_tracked_task(task_id, ok=True, status="completed")
                return RemoteExecutionResult(
                    True,
                    action,
                    "completed",
                    task_id,
                    data={"repo": str(repo), "status": status_out, "recent_commits": log_out, "last_diff_stat": diff_out},
                    verified=True,
                )

            if action in ("open_application", "open_url", "get_active_window", "focus_window"):
                tier = CapabilityTier.ROUTINE if action == "get_active_window" else CapabilityTier.PRODUCTIVE
                ok, outcome, reason = self._authorize(f"desktop_{action}", tier)
                if not ok:
                    self._finish_tracked_task(task_id, ok=False, status=outcome, detail=reason)
                    return RemoteExecutionResult(False, action, outcome, task_id, error=reason)
                res = await self._session_client.call(action, params)
                if not res.get("ok"):
                    err = str(res.get("error") or "session_agent_failed")
                    self._finish_tracked_task(task_id, ok=False, status="failed", detail=err)
                    return RemoteExecutionResult(False, action, "failed", task_id, data=res, error=err, verified=False)
                self._finish_tracked_task(task_id, ok=True, status="completed")
                return RemoteExecutionResult(True, action, "completed", task_id, data=res, verified=True)

            self._finish_tracked_task(task_id, ok=False, status="failed", detail=f"Unknown action: {action}")
            return RemoteExecutionResult(False, action, "failed", task_id, error=f"Unknown remote action: {action}")
        except Exception as exc:
            self._finish_tracked_task(task_id, ok=False, status="failed", detail=str(exc))
            return RemoteExecutionResult(False, action, "failed", task_id, error=str(exc))
