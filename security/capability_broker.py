"""Phase 4 capability broker: one hard policy boundary for agent actions."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping
from agent_system.workspace_policy import WorkspacePolicy, WorkspacePolicyError

RISK = {"read_only": 0, "reversible": 1, "destructive": 2, "system_control": 3}

@dataclass(frozen=True)
class CapabilityGrant:
    agent_id: str
    capabilities: frozenset[str]
    max_risk: str = "reversible"
    network: bool = False
    process_creation: bool = False
    filesystem_write: bool = False
    workspace_only: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

class CapabilityDenied(PermissionError):
    pass

class CapabilityBroker:
    """Authoritative capability/risk gate. ToolRegistry remains the execution choke point."""
    def __init__(self, workspace_policy: WorkspacePolicy, *, default_max_risk: str = "reversible"):
        if default_max_risk not in RISK: raise ValueError("invalid default_max_risk")
        self.workspace_policy = workspace_policy
        self.default_max_risk = default_max_risk
        self._grants: dict[str, CapabilityGrant] = {}

    def grant(self, grant: CapabilityGrant) -> None:
        if grant.max_risk not in RISK: raise ValueError("invalid max_risk")
        self._grants[grant.agent_id] = grant

    def revoke(self, agent_id: str) -> None: self._grants.pop(agent_id, None)
    def get(self, agent_id: str) -> CapabilityGrant | None: return self._grants.get(agent_id)

    def authorize(self, agent_id: str, capability: str, *, risk_tier: str = "read_only", path: str | None = None, write: bool = False) -> None:
        g = self._grants.get(agent_id)
        if g is None: raise CapabilityDenied(f"agent {agent_id!r} has no capability grant")
        if risk_tier not in RISK or RISK[risk_tier] > RISK[g.max_risk]:
            raise CapabilityDenied(f"risk {risk_tier!r} exceeds grant ceiling {g.max_risk!r}")
        if capability not in g.capabilities:
            raise CapabilityDenied(f"agent {agent_id!r} lacks capability {capability!r}")
        if capability == "network" and not g.network: raise CapabilityDenied("network capability denied")
        if capability == "process_creation" and not g.process_creation: raise CapabilityDenied("process creation denied")
        if capability == "filesystem_write" and not g.filesystem_write: raise CapabilityDenied("filesystem write denied")
        if path is not None:
            try: self.workspace_policy.check(path, write=write)
            except WorkspacePolicyError as exc: raise CapabilityDenied(str(exc)) from exc

    def authorize_tool(self, agent_id: str, tool_name: str, risk_tier: str, kwargs: dict[str, Any]) -> None:
        cap = self._tool_capability(tool_name, kwargs)
        path = kwargs.get("path") or kwargs.get("destination")
        self.authorize(agent_id, cap, risk_tier=risk_tier, path=path, write=cap == "filesystem_write")

    @staticmethod
    def _tool_capability(name: str, kwargs: dict[str, Any]) -> str:
        if name.startswith("workspace.") or name in {"hand.read_file", "hand.find_file", "hand.list_dir"}: return "filesystem_read"
        if name in {"hand.create_file","hand.write_file","hand.append_file","hand.rename_file","hand.move_file","hand.copy_file","hand.delete_file","hand.create_dir","hand.move_dir","hand.rename_dir","hand.remove_dir"}: return "filesystem_write"
        if name in {"hand.execute_command"}: return "process_creation"
        if name.startswith("api."): return "network"
        if name in {"hand.open_application","hand.focus_application","hand.close_application","hand.open_file"}: return "application_control"
        if name.startswith("hand."): return "input_control"
        return "tool"
