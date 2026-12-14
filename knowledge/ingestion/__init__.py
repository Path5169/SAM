"""SAM Ingestion Pipeline.

Transforms raw information and experience into knowledge-ready structures.
Answers "can this be transformed into a form SAM can use?" -- it never
asks what something means; that remains the Brain's responsibility.

Formerly `components/ingestion` -- moved and renamed as part of the
architecture consolidation. The pipeline responsibility itself is real
and unchanged; only the biological framing is gone.

Public surface:
    IngestionPipeline    - composition root; call cycle() once per tick
    IngestionResult       - per-item outcome of an ingestion cycle
    IntakeDomain / RawIntake      - the category and normalized envelope of submitted material
    NutrientPackage               - the knowledge-ready output handed to the Brain
    NutrientUnit / NutrientType     - typed, syntactically-extracted informational components
    Chunk                            - a context-preserving group of segments within a package
"""
from .core.pipeline import IngestionPipeline, IngestionResult
from .intake.intake_models import IntakeDomain, RawIntake
from .packaging.nutrient_packaging import NutrientPackage
from .extraction.nutrient_models import NutrientUnit, NutrientType
from .chunking.chunking_engine import Chunk

__all__ = [
    "IngestionPipeline",
    "IngestionResult",
    "IntakeDomain",
    "RawIntake",
    "NutrientPackage",
    "NutrientUnit",
    "NutrientType",
    "Chunk",
]
