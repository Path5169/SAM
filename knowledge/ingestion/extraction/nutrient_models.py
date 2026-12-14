"""Nutrient primitives: the typed, syntactically-extracted informational
components the rest of the application can build knowledge from.

Extraction identifies structure and surface patterns -- it never evaluates
truth, importance, or meaning. confidence reflects the strength of the
syntactic match, not a claim about correctness.
"""
from dataclasses import dataclass, field
from enum import Enum


class NutrientType(Enum):
    FACT = "fact"
    PROCEDURE = "procedure"
    RELATIONSHIP = "relationship"
    PATTERN = "pattern"
    DEFINITION = "definition"
    EXAMPLE = "example"
    REFERENCE = "reference"
    STRUCTURE = "structure"


@dataclass(frozen=True)
class NutrientUnit:
    nutrient_type: NutrientType
    content: str
    source_segment_id: str
    confidence: float
    metadata: dict = field(default_factory=dict)
