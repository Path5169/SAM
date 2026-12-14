"""Governed, local model-evolution infrastructure for SAM.

This package deliberately has no import-time model loading or training side
effects.  The registry is the first integration point and is safe to use in
unit tests or from the runtime composition root.
"""

from .registry import EvolutionRegistry, ExperimentState, RegistryError

__all__ = ["EvolutionRegistry", "ExperimentState", "RegistryError"]
