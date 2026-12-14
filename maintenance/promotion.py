"""maintenance/promotion.py

Runtime vs. Development Separation, Backup, Controlled Promotion & Rollback.

Ensures SAM's stable Production Runtime and isolated Development workspace
never share mutable databases or live runtime files, and enforces a gated
promotion pipeline:
  1. Verify dev and prod roots/data dirs are strictly separated.
  2. Run test gate in development environment.
  3. Take & verify atomic SQLite + config backup of production state.
  4. Promote verified files to production.
  5. Run production startup/health gate; auto-rollback if health check fails.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

_log = logging.getLogger("sam.maintenance.promotion")


class EnvironmentRole(str, Enum):
    PRODUCTION = "production"
    DEVELOPMENT = "development"


@dataclass(frozen=True)
class EnvironmentConfig:
    prod_app_root: Path
    prod_data_dir: Path
    dev_app_root: Path
    dev_data_dir: Path
    backups_dir: Path

    def validate_separation(self) -> None:
        """Raise ValueError if development and production share app or data directories."""
        if self.prod_app_root.resolve() == self.dev_app_root.resolve():
            raise ValueError("Development app_root must be isolated from Production app_root")
        if self.prod_data_dir.resolve() == self.dev_data_dir.resolve():
            raise ValueError("Development data_dir must be isolated from Production data_dir")


@dataclass
class BackupManifest:
    backup_id: str
    created_at: float
    backup_dir: Path
    files: dict[str, str] = field(default_factory=dict)  # relative_name -> sha256


@dataclass
class PromotionResult:
    promoted: bool
    rolled_back: bool
    backup_id: str | None = None
    promoted_files: list[str] = field(default_factory=list)
    reason: str = ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def backup_sqlite_db(src_db: Path, dst_db: Path) -> str:
    """Atomic online SQLite backup using sqlite3.Connection.backup()."""
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(str(src_db), timeout=30.0)
    try:
        dst_conn = sqlite3.connect(str(dst_db), timeout=30.0)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()
    return _sha256_file(dst_db)


def create_production_backup(config: EnvironmentConfig) -> BackupManifest:
    """Create a verified snapshot of production SQLite databases and config files."""
    backup_id = f"bkp-{int(time.time() * 1000)}"
    bkp_dir = config.backups_dir / backup_id
    bkp_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {}
    for db_name in ("memory.db", "tasks.db"):
        src = config.prod_data_dir / db_name
        if src.is_file():
            dst = bkp_dir / "data" / db_name
            files[f"data/{db_name}"] = backup_sqlite_db(src, dst)

    env_file = config.prod_app_root / ".env"
    if env_file.is_file():
        dst_env = bkp_dir / ".env"
        shutil.copy2(env_file, dst_env)
        files[".env"] = _sha256_file(dst_env)

    manifest = BackupManifest(
        backup_id=backup_id,
        created_at=time.time(),
        backup_dir=bkp_dir,
        files=files,
    )
    (bkp_dir / "manifest.json").write_text(
        json.dumps(
            {
                "backup_id": manifest.backup_id,
                "created_at": manifest.created_at,
                "files": manifest.files,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _log.info("Created production backup %s (%d files)", backup_id, len(files))
    return manifest


def verify_backup(backup_dir: Path) -> bool:
    """Verify every file in a backup directory matches its manifest SHA256."""
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, expected_hash in data.get("files", {}).items():
        target = backup_dir / rel
        if not target.is_file() or _sha256_file(target) != expected_hash:
            return False
    return True


def restore_production_backup(backup_dir: Path, config: EnvironmentConfig) -> None:
    """Restore production databases and config from a verified backup."""
    if not verify_backup(backup_dir):
        raise RuntimeError(f"Backup verification failed for {backup_dir}; refusing restore")
    data = json.loads((backup_dir / "manifest.json").read_text(encoding="utf-8"))
    for rel in data.get("files", {}):
        src = backup_dir / rel
        if rel.startswith("data/"):
            dst = config.prod_data_dir / rel[len("data/"):]
            backup_sqlite_db(src, dst)
        elif rel == ".env":
            shutil.copy2(src, config.prod_app_root / ".env")
    _log.warning("Restored production state from backup %s", data.get("backup_id"))


def is_write_allowed_in_role(role: EnvironmentRole, target_path: Path, config: EnvironmentConfig) -> bool:
    """Block Development SAM from directly modifying Production runtime files or databases."""
    if role == EnvironmentRole.PRODUCTION:
        return True
    resolved = target_path.expanduser().resolve()
    for protected in (config.prod_app_root.resolve(), config.prod_data_dir.resolve()):
        if resolved == protected or protected in resolved.parents:
            return False
    return True


def promote_change(
    config: EnvironmentConfig,
    relative_paths: list[str],
    *,
    test_gate: Callable[[], bool],
    health_gate: Callable[[], bool],
) -> PromotionResult:
    """Promote verified dev files to production with backup and automatic rollback."""
    config.validate_separation()

    if not relative_paths:
        return PromotionResult(promoted=False, rolled_back=False, reason="No files specified for promotion")

    if not test_gate():
        return PromotionResult(promoted=False, rolled_back=False, reason="Development test gate failed; promotion aborted")

    manifest = create_production_backup(config)
    if not verify_backup(manifest.backup_dir):
        return PromotionResult(
            promoted=False,
            rolled_back=False,
            backup_id=manifest.backup_id,
            reason="Production backup verification failed; promotion aborted",
        )

    # Save pre-promotion production code copies for clean rollback
    code_rollback_dir = manifest.backup_dir / "code_orig"
    existed_before: dict[str, bool] = {}
    for rel in relative_paths:
        prod_file = config.prod_app_root / rel
        existed_before[rel] = prod_file.is_file()
        if prod_file.is_file():
            orig_dst = code_rollback_dir / rel
            orig_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prod_file, orig_dst)

    # Copy verified files from dev -> prod
    promoted_list: list[str] = []
    for rel in relative_paths:
        src = config.dev_app_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Dev file missing for promotion: {src}")
        dst = config.prod_app_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        promoted_list.append(rel)

    # Validate production startup/health; rollback automatically on failure
    healthy = False
    try:
        healthy = bool(health_gate())
    except Exception as exc:
        _log.error("Production health gate raised: %s", exc)
        healthy = False

    if not healthy:
        for rel in promoted_list:
            prod_file = config.prod_app_root / rel
            orig_file = code_rollback_dir / rel
            if existed_before.get(rel) and orig_file.is_file():
                shutil.copy2(orig_file, prod_file)
            elif not existed_before.get(rel) and prod_file.exists():
                prod_file.unlink()
        restore_production_backup(manifest.backup_dir, config)
        return PromotionResult(
            promoted=False,
            rolled_back=True,
            backup_id=manifest.backup_id,
            promoted_files=promoted_list,
            reason="Production health gate failed; automatically rolled back code and state",
        )

    _log.info("Promoted %d file(s) to production (backup=%s)", len(promoted_list), manifest.backup_id)
    return PromotionResult(
        promoted=True,
        rolled_back=False,
        backup_id=manifest.backup_id,
        promoted_files=promoted_list,
        reason="Test gate and production health gate passed",
    )
