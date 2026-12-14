from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PerceptionSignal:
    """
    Raw sensory data captured by a module before normalization.

    SensorySignals are internal to the Perception pipeline.
    Only PerceptionEvents cross the boundary into the Event Bus.
    """

    raw_data: Any
    source_module: str
    signal_type: str
    captured_at: float = field(default_factory=time.monotonic)
    metadata: dict = field(default_factory=dict)
