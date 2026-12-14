"""Scenario: codebase digestion.

Source repository file -> Parsing (code-aware segmentation) -> Relationship
extraction -> Chunking -> Prepared output. No semantic understanding of
the code occurs here -- "inherits from" is a syntactic pattern match, not
an evaluation of the class hierarchy's correctness.
"""
from ingestion import IngestionPipeline, IntakeDomain

SOURCE = '''class Animal:
    def speak(self):
        raise NotImplementedError

class Dog(Animal):
    def speak(self):
        return "Woof"

Dog inherits from Animal
'''


class MockModulationSource:
    """Relationship extraction only runs at DEEP depth; this stands in for
    an Regulation reporting a mode that calls for full thoroughness."""

    def current_mode_name(self) -> str:
        return "focused"

    def current_focus_modulation(self) -> float:
        return 0.0

    def current_caution_modulation(self) -> float:
        return 0.0


def run() -> None:
    core = IngestionPipeline(modulation_source=MockModulationSource())
    core.initialize()
    core.activate()

    core.submit_intake(IntakeDomain.CODE, "repo:animals.py", SOURCE)
    result = core.cycle()[0]

    print(f"digested: {result.success}")
    for chunk in result.package.chunks:
        print(f"  chunk {chunk.order}: {chunk.char_count} chars, segments={len(chunk.segment_ids)}")
    for unit in result.package.nutrient_units:
        print(f"  [{unit.nutrient_type.value}] {unit.content[:60]!r}")


if __name__ == "__main__":
    run()
