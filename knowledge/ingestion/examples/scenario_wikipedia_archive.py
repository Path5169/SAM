"""Scenario: Wikipedia archive digestion.

Knowledge Archive excerpt -> Intake -> Parsing -> Cleaning -> Nutrient
Extraction -> Chunking -> Nutrient Packaging -> Brain-ready structures.
"""
from ingestion import IngestionPipeline, IntakeDomain

ARTICLE = """# Photosynthesis

Photosynthesis is a process used by plants to convert light energy into chemical energy.

Chlorophyll is a pigment that absorbs light, mainly in the blue and red wavelengths.

## Light-Dependent Reactions

1. Light is absorbed by chlorophyll.
2. Water molecules are split, releasing oxygen.
3. ATP and NADPH are produced.

For example, sunflowers visibly track the sun across the sky during the day.

See https://en.wikipedia.org/wiki/Photosynthesis for more detail.
"""


def run() -> None:
    core = IngestionPipeline()
    core.initialize()
    core.activate()

    core.submit_intake(IntakeDomain.KNOWLEDGE_ARCHIVE, "wiki:photosynthesis", ARTICLE)
    result = core.cycle()[0]

    print(f"digested: {result.success}")
    package = result.package
    print(f"chunks produced: {len(package.chunks)}")
    print(f"nutrient units extracted: {len(package.nutrient_units)}")
    for unit in package.nutrient_units:
        print(f"  [{unit.nutrient_type.value}] {unit.content[:60]!r}")


if __name__ == "__main__":
    run()
