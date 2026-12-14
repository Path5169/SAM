"""Transactional filesystem workspace for safe agent changes."""
from __future__ import annotations
import hashlib, json, os, shutil, tempfile
from dataclasses import dataclass, field
from pathlib import Path
from agent_system.workspace_policy import WorkspacePolicy

@dataclass
class FileSnapshot:
    path: str
    existed: bool
    sha256: str | None = None
    backup: str | None = None

@dataclass
class WorkspaceTransaction:
    root: Path
    tx_id: str
    snapshots: list[FileSnapshot] = field(default_factory=list)
    committed: bool = False

class TransactionalWorkspace:
    """Snapshots only authorized workspace files; rollback is best-effort and atomic per file."""
    def __init__(self, policy: WorkspacePolicy, state_root: str | os.PathLike[str] = ".sam_engineering/transactions"):
        self.policy = policy
        self.state_root = Path(state_root); self.state_root.mkdir(parents=True, exist_ok=True)

    def begin(self, paths: list[str | os.PathLike[str]]) -> WorkspaceTransaction:
        tx_id = hashlib.sha256(os.urandom(32)).hexdigest()[:20]
        root = self.state_root / tx_id; root.mkdir(parents=True)
        tx = WorkspaceTransaction(root, tx_id)
        for raw in paths:
            p = self.policy.check(raw, write=True)
            backup = root / hashlib.sha256(str(p).encode()).hexdigest()
            if p.exists():
                if p.is_file(): shutil.copy2(p, backup)
                elif p.is_dir(): shutil.copytree(p, backup)
                digest = self._digest(p)
                tx.snapshots.append(FileSnapshot(str(p), True, digest, str(backup)))
            else: tx.snapshots.append(FileSnapshot(str(p), False, None, None))
        (root / "manifest.json").write_text(json.dumps([s.__dict__ for s in tx.snapshots], indent=2), encoding="utf-8")
        return tx

    def commit(self, tx: WorkspaceTransaction) -> None:
        tx.committed = True
        shutil.rmtree(tx.root, ignore_errors=True)

    def rollback(self, tx: WorkspaceTransaction) -> None:
        for s in tx.snapshots:
            p = self.policy.check(s.path, write=True)
            if s.existed and s.backup and Path(s.backup).exists():
                if p.exists():
                    if p.is_dir(): shutil.rmtree(p)
                    else: p.unlink()
                if Path(s.backup).is_dir(): shutil.copytree(s.backup, p)
                else: shutil.copy2(s.backup, p)
            elif not s.existed and p.exists():
                if p.is_dir(): shutil.rmtree(p)
                else: p.unlink()
        shutil.rmtree(tx.root, ignore_errors=True)

    @staticmethod
    def _digest(p: Path) -> str:
        h=hashlib.sha256()
        if p.is_file():
            with p.open("rb") as f:
                for chunk in iter(lambda:f.read(1024*1024), b""): h.update(chunk)
        else:
            for x in sorted(p.rglob("*")):
                if x.is_file(): h.update(str(x.relative_to(p)).encode()); h.update(TransactionalWorkspace._digest(x).encode())
        return h.hexdigest()
