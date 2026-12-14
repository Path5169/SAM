"""
training/weekly_pipeline/capabilities_compat.py

config.py keeps `required_capability` as a plain string (so the config
file doesn't need to import model_orchestrator just to be read/edited).
This converts it to the real Capability enum at the point of use.
"""
from __future__ import annotations

from core.model_orchestrator.capabilities import Capability


def capability_from_name(name: str) -> Capability:
    try:
        return Capability(name.lower())
    except ValueError as exc:
        valid = ", ".join(c.value for c in Capability)
        raise ValueError(f"'{name}' is not a known capability. Valid options: {valid}") from exc
