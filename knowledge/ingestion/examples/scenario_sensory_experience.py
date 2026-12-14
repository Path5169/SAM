"""Scenario: sensory experience digestion.

Experience stream (the shape future Perception intake is expected to
take) -> Transformation -> Pattern extraction -> Nutrient packaging ->
prepared knowledge units. The Ingestion does not interpret the
observations -- it only structures and chunks them.
"""
from ingestion import IngestionPipeline, IntakeDomain

OBSERVATIONS = [
    {"sensor": "vision", "event": "object_detected", "label": "door", "confidence": 0.91},
    {"sensor": "vision", "event": "object_detected", "label": "door", "confidence": 0.91},
    {"sensor": "audio", "event": "sound_detected", "label": "footsteps", "confidence": 0.74},
]


def run() -> None:
    core = IngestionPipeline()
    core.initialize()
    core.activate()

    core.submit_intake(IntakeDomain.EXPERIENCE_STREAM, "experience:session-42", OBSERVATIONS)
    result = core.cycle()[0]

    print(f"digested: {result.success}")
    print(f"segments chunked: {sum(len(c.segment_ids) for c in result.package.chunks)}")
    for unit in result.package.nutrient_units:
        print(f"  [{unit.nutrient_type.value}] {unit.content[:60]!r}")


if __name__ == "__main__":
    run()
