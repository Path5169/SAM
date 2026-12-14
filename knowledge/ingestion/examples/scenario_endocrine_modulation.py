"""Scenario: Endocrine-modulated digestive intensity.

Demonstrates the explicit Endocrine integration requirement -- the same
article digested twice under two different modulation states, using a
lightweight mock standing in for the Regulation's public interface
(see interfaces.ports.ModulationSource). The Ingestion
does not regulate the application; it only adapts its own throughput and
extraction depth to whatever mode the Regulation reports.
"""
from ingestion import IngestionPipeline, IntakeDomain

ARTICLE = """# Photosynthesis

Photosynthesis is a process used by plants to convert light energy into chemical energy.

## Light-Dependent Reactions

1. Light is absorbed by chlorophyll.
2. Water molecules are split, releasing oxygen.
3. ATP and NADPH are produced.

Chlorophyll is part of the thylakoid membrane.
"""


class MockModulationSource:
    """Stands in for RegulationCore's public surface. Only the three
    fields the Ingestion reads are implemented."""

    def __init__(self, mode_name: str):
        self._mode_name = mode_name

    def current_mode_name(self) -> str:
        return self._mode_name

    def current_focus_modulation(self) -> float:
        return 0.0

    def current_caution_modulation(self) -> float:
        return 0.0


def _digest_under(mode_name: str) -> None:
    core = IngestionPipeline(modulation_source=MockModulationSource(mode_name))
    core.initialize()
    core.activate()
    core.submit_intake(IntakeDomain.KNOWLEDGE_ARCHIVE, f"wiki:photosynthesis:{mode_name}", ARTICLE)
    result = core.cycle()[0]

    types_seen = sorted({u.nutrient_type.value for u in result.package.nutrient_units})
    print(f"mode={mode_name}: nutrient_units={len(result.package.nutrient_units)} types={types_seen}")


def run() -> None:
    print("Same article, different modulation states:")
    _digest_under("recovery")   # low intensity: shallow extraction, reduced throughput
    _digest_under("focused")    # high intensity: deep extraction surfaces procedure/relationship/pattern


if __name__ == "__main__":
    run()
