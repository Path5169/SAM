"""Application and data directory resolution for SAM (dev and frozen builds)."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running from a packaged/frozen executable."""
    return bool(getattr(sys, "frozen", False))


def app_root() -> Path:
    """Return the application root directory."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def bundle_root() -> Path:
    """Return the read-only bundled assets root (_MEIPASS in frozen builds, repo root in dev)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return app_root()


def data_root() -> Path:
    """Return the writable data root directory."""
    override = (os.environ.get("SAM_DATA_DIR") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if is_frozen():
        if sys.platform.startswith("win"):
            base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        elif sys.platform == "darwin":
            base = Path.home() / "Library" / "Application Support"
        else:
            base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        return (base / "SAM").resolve()
    return app_root()


def plugins_dir() -> Path:
    """Return the directory where SAM plugins are discovered."""
    override = (os.environ.get("SAM_PLUGINS_DIR") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if is_frozen():
        return data_root() / "plugins"
    return app_root() / "plugins"


def ensure_data_dirs() -> dict[str, Path]:
    """Ensure core writable subdirectories exist under data_root()."""
    root = data_root()
    layout = {
        "data_root": root,
        "db": root / "db",
        "logs": root / "logs",
        "temp": root / "temp",
    }
    for path in layout.values():
        path.mkdir(parents=True, exist_ok=True)
    return layout
