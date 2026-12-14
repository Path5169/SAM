"""Filesystem sandbox policy for SAM tools and agents."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Iterable


class WorkspacePolicyError(PermissionError):
    """Raised when a filesystem path violates workspace sandbox rules."""


_UNIX_HOME_RE = re.compile(r"^/(?:Users|home)/[^/]+(?:/(.*))?$")
_HOME_RELATIVE_FIRST_PARTS = {
    "desktop",
    "documents",
    "downloads",
    "pictures",
    "projects",
    "onedrive",
}


def _default_sensitive_roots() -> list[Path]:
    home = Path.home()
    return [
        home / ".ssh",
        home / ".aws",
        home / ".gnupg",
        home / ".kube",
        home / ".docker",
        home / ".azure",
        home / ".config" / "gcloud",
    ]


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


class WorkspacePolicy:
    """Enforces allowed, blocked, and read-only filesystem roots."""

    def __init__(
        self,
        allowed_roots: Iterable[str | Path] | None = None,
        blocked_roots: Iterable[str | Path] | None = None,
        read_only_roots: Iterable[str | Path] | None = None,
        *,
        _include_default_blocklist: bool = True,
    ) -> None:
        self.allowed_roots: list[Path] = [
            Path(p).expanduser().resolve() for p in (allowed_roots or ())
        ]
        blocked = [Path(p).expanduser().resolve() for p in (blocked_roots or ())]
        if _include_default_blocklist:
            blocked.extend(p.resolve() for p in _default_sensitive_roots())
        self.blocked_roots: list[Path] = blocked
        self.read_only_roots: list[Path] = [
            Path(p).expanduser().resolve() for p in (read_only_roots or ())
        ]

    def _normalize(self, raw: str | Path) -> Path:
        text = str(raw)
        if not text or not text.strip():
            raise WorkspacePolicyError("Empty path is not allowed.")
        if "\x00" in text:
            raise WorkspacePolicyError("Null byte in path is not allowed.")
        if sys.platform.startswith("win"):
            m = _UNIX_HOME_RE.match(text.replace("\\", "/"))
            if m:
                rel = (m.group(1) or "").lstrip("/")
                return (Path.home() / rel).resolve()
        candidate = Path(text).expanduser()
        if not candidate.is_absolute() and candidate.parts:
            if candidate.parts[0].casefold() in _HOME_RELATIVE_FIRST_PARTS:
                return (Path.home() / candidate).resolve()
        return candidate.resolve()

    def check(self, path: str | Path, *, write: bool = False) -> Path:
        """Validate path against blocked/allowed/read-only roots and return resolved Path."""
        resolved = self._normalize(path)
        for blocked in self.blocked_roots:
            if _is_within(resolved, blocked):
                raise WorkspacePolicyError(f"Path '{resolved}' is inside blocked root '{blocked}'.")
        if not any(_is_within(resolved, root) for root in self.allowed_roots):
            raise WorkspacePolicyError(f"Path '{resolved}' is outside allowed workspace roots.")
        if write:
            for ro in self.read_only_roots:
                if _is_within(resolved, ro):
                    raise WorkspacePolicyError(f"Write denied inside read-only root '{ro}'.")
        return resolved

    def is_allowed(self, path: str | Path, *, write: bool = False) -> bool:
        try:
            self.check(path, write=write)
            return True
        except WorkspacePolicyError:
            return False


def default_policy() -> WorkspacePolicy:
    """Build the default user workspace policy."""
    home = Path.home()
    roots: list[Path] = [
        home,
        home / "Desktop",
        home / "OneDrive" / "Desktop",
        home / "Documents",
        home / "Downloads",
        home / "Pictures",
        home / "Projects",
        Path.cwd(),
    ]
    extra = (os.environ.get("SAM_ALLOWED_ROOTS") or "").strip()
    if extra:
        for item in extra.split(os.pathsep):
            if item.strip():
                roots.append(Path(item.strip()))
    if os.environ.get("SAM_ALLOW_SYSTEM_DRIVES", "").strip() in {"1", "true", "True"}:
        roots.append(Path(Path.cwd().anchor))
    return WorkspacePolicy(allowed_roots=roots)
