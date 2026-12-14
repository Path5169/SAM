"""Tests for SemanticMemoryWriter's memory_core integration.

The original bug: _write_to_memory_core called store_semantic()/store()/
store_procedural(), none of which exist on MemoryCore -- so every concept
KAMS tried to persist into memory silently failed (concepts still
reached Brain.long_term_memory, which is why it went unnoticed for a
while). Fixed to use the real API (learn()/learn_skill()/recall()).
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
# repo root (brain/ moved out of components/sam_brain_v2, biological-metaphor
# dissolution pass). Also fixes a pre-existing stale reference this file
# carried to "components/memory" -- that component was itself already
# relocated to top-level memory/ in an earlier pass (see paths.py's
# memory entry); "memory" resolves from the repo root directly,
# same as "brain" now does, so a single sys.path entry covers both.
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))

if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from memory import MemoryCore  # noqa: E402
from brain.knowledge_acquisition_mastery.semantic_memory_writer.writer import (  # noqa: E402
    SemanticMemoryWriter,
)
from brain.knowledge_acquisition_mastery.models import (  # noqa: E402
    KnowledgeConcept, MasteryLevel, SkillProfile,
)
from brain.knowledge_acquisition_mastery.models.core import ConceptType  # noqa: E402


def _run(coro):
    return asyncio.run(coro)


def test_concept_write_succeeds_and_survives_restart():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "memory.db")

        mc1 = MemoryCore(db_path=db_path)
        mc1.initialize()
        writer1 = SemanticMemoryWriter(brain=None, memory_core=mc1)
        concept = KnowledgeConcept(
            goal_id="g1", topic="asyncio", name="race_condition_fix",
            concept_type=ConceptType.FACT, content="use a lock to prevent races",
            importance=0.8, confidence=0.75, tags=["asyncio", "concurrency"],
        )
        assert _run(writer1.write_concept(concept)) is True
        mc1.shutdown()

        mc2 = MemoryCore(db_path=db_path)
        mc2.initialize()
        writer2 = SemanticMemoryWriter(brain=None, memory_core=mc2)
        found = _run(writer2.recall_related("asyncio", goal_id="g1", limit=5))
        assert len(found) == 1
        assert found[0].content == "use a lock to prevent races"
        assert found[0].confidence == 0.75
        mc2.shutdown()


def test_skill_write_succeeds():
    with tempfile.TemporaryDirectory() as tmp:
        mc = MemoryCore(db_path=os.path.join(tmp, "memory.db"))
        mc.initialize()
        writer = SemanticMemoryWriter(brain=None, memory_core=mc)
        profile = SkillProfile(
            goal_id="g1", topic="asyncio_debugging",
            overall_mastery=MasteryLevel.ADVANCED, overall_confidence=0.7,
        )
        assert _run(writer.write_skill(profile)) is True
        skill = mc.procedural.retrieve_by_skill("kams:asyncio_debugging")
        assert skill is not None
        assert skill.domain == "asyncio_debugging"
        mc.shutdown()


if __name__ == "__main__":
    test_concept_write_succeeds_and_survives_restart()
    test_skill_write_succeeds()
    print("All tests passed.")
