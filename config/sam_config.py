"""SAM configuration loader."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .app_paths import plugins_dir as default_plugins_dir


@dataclass
class SAMConfig:
    plugins_dir: Path = field(default_factory=default_plugins_dir)
    enabled_plugins: tuple[str, ...] = ()
    llm_model: str = "qwen2.5:7b"
    ollama_host: str = "http://127.0.0.1:11434"
    port: int = 8899
    enable_server_microphone_attention: bool = False
    speech_engine: str = "null"
    # SAM's own Google account. Not a secret (credentials live only in the DPAPI vault).
    # Integrations that represent SAM's identity refuse to connect to any other account.
    sam_mailbox_address: str = "SAM18112345@gmail.com"


def sam_mailbox_address() -> str:
    """Return the configured address of SAM's own mailbox (lower-cased, may be empty)."""
    raw = os.environ.get("SAM_MAILBOX_ADDRESS")
    if raw is not None:
        return raw.strip().lower()
    return SAMConfig.sam_mailbox_address.strip().lower()


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


def _parse_port_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        port = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid port for {name}: {raw!r}") from exc
    if not (0 <= port <= 65535):
        raise ValueError(f"{name} must be between 0 and 65535, got {port}")
    return port


def load_config() -> SAMConfig:
    raw_plugins = (os.environ.get("SAM_ENABLED_PLUGINS") or "").strip()
    enabled = tuple(p.strip() for p in raw_plugins.split(",") if p.strip()) if raw_plugins else ()
    return SAMConfig(
        plugins_dir=default_plugins_dir(),
        enabled_plugins=enabled,
        llm_model=os.environ.get("SAM_LLM_MODEL", "qwen2.5:7b"),
        ollama_host=os.environ.get("SAM_OLLAMA_HOST", "http://127.0.0.1:11434"),
        port=_parse_port_env("SAM_PORT", 8899),
        enable_server_microphone_attention=_parse_bool_env("SAM_ENABLE_SERVER_MIC_ATTENTION", False),
        speech_engine=(os.environ.get("SAM_SPEECH_ENGINE") or "null").strip() or "null",
        sam_mailbox_address=sam_mailbox_address(),
    )
