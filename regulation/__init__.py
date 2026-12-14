"""SAM Regulation module.

Long-term regulation and modulation for the application. This package answers
"how should the application be tuned right now?" -- it never decides what the
application should do; that remains the Brain's responsibility.

Public surface:
    RegulationCore        - composition root; call tick() once per application cycle
    TriggerEvent/Source   - how other components report conditions worth regulating for
    InfluenceSnapshot     - the read-only modulation output other components consume
    Mode                  - the application's current operating mode
"""
from .core.regulation_core import RegulationCore
from .triggers.trigger_framework import TriggerEvent, TriggerSource
from .influence.influence_engine import InfluenceSnapshot
from .modes.mode import Mode
from .signals.signal import SignalType

__all__ = [
    "RegulationCore",
    "TriggerEvent",
    "TriggerSource",
    "InfluenceSnapshot",
    "Mode",
    "SignalType",
]
