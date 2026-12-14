"""Phase 4 safe computer-control façade.

Agents receive a capability-scoped controller instead of direct OS primitives.
All filesystem paths go through WorkspacePolicy; commands go through SafeProcessSandbox;
mutations can be transactional.
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterable
from .capability_broker import CapabilityBroker
from .sandbox_runtime import SafeProcessSandbox, SandboxResult
from .transactional_workspace import TransactionalWorkspace, WorkspaceTransaction

class SafeComputerController:
    def __init__(self, broker: CapabilityBroker, *, sandbox: SafeProcessSandbox | None = None, transactions: TransactionalWorkspace | None = None):
        self.broker=broker; self.sandbox=sandbox or SafeProcessSandbox(); self.transactions=transactions or TransactionalWorkspace(broker.workspace_policy)
    def run_command(self, agent_id: str, command: str | list[str], cwd: str, *, risk_tier: str = "reversible") -> SandboxResult:
        self.broker.authorize(agent_id, "process_creation", risk_tier=risk_tier)
        root=self.broker.workspace_policy.check(cwd, write=False)
        return self.sandbox.run(command, root)
    def read_file(self, agent_id: str, path: str) -> str:
        self.broker.authorize(agent_id, "filesystem_read", path=path)
        p=self.broker.workspace_policy.check(path, write=False)
        return p.read_text(encoding="utf-8", errors="replace")
    def write_file(self, agent_id: str, path: str, content: str) -> str:
        self.broker.authorize(agent_id, "filesystem_write", risk_tier="reversible", path=path, write=True)
        p=self.broker.workspace_policy.check(path, write=True); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(content,encoding="utf-8"); return str(p)
    def begin_transaction(self, agent_id: str, paths: Iterable[str]) -> WorkspaceTransaction:
        for p in paths: self.broker.authorize(agent_id,"filesystem_write",risk_tier="reversible",path=p,write=True)
        return self.transactions.begin(list(paths))
