"""runtime: the user-facing layer and sole lifecycle coordinator of SAM.

Definitive Architecture Layer 6 & Phase 10:
Single authoritative runtime coordinator (SAMRuntime) managing startup,
operation, verification, and shutdown.
"""
from __future__ import annotations

from .core.controller import RuntimeOrchestrator
from .orchestrator.bootstrap import start_runtime, stop_runtime
from .orchestrator.context import RuntimeContext

# Authoritative lifecycle coordinator alias
SAMRuntime = RuntimeOrchestrator

__all__ = [
    "SAMRuntime",
    "RuntimeOrchestrator",
    "start_runtime",
    "stop_runtime",
    "RuntimeContext",
]
