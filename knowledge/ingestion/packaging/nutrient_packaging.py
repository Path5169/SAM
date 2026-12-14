"""Prepares finished nutrient packages -- the knowledge-ready structures
handed to the Brain (and, eventually, Memory).

The Ingestion prepares this output; it does not store it.
"""
from dataclasses import dataclass, field
from itertools import count
from ..intake.intake_models import IntakeDomain
from ..chunking.chunking_engine import Chunk
from ..extraction.nutrient_models import NutrientUnit

_package_counter = count(1)


@dataclass(frozen=True)
class NutrientPackage:
    package_id: str
    source_domain: IntakeDomain
    source_identifier: str
    created_at_tick: int
    chunks: list[Chunk]
    nutrient_units: list[NutrientUnit]
    provenance: dict = field(default_factory=dict)


class NutrientPackager:
    def package(self, domain: IntakeDomain, identifier: str, tick: int,
                chunks: list[Chunk], nutrient_units: list[NutrientUnit],
                provenance: dict) -> NutrientPackage:
        return NutrientPackage(
            package_id=f"pkg-{next(_package_counter)}",
            source_domain=domain,
            source_identifier=identifier,
            created_at_tick=tick,
            chunks=chunks,
            nutrient_units=nutrient_units,
            provenance=provenance,
        )
