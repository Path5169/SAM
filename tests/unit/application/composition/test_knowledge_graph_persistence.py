"""Tests for KnowledgeGraphService persistence.

Before this: the graph's own to_dict()/from_dict() existed ("for
persistence via sleep consolidation") but nothing ever called them --
same shape of gap memory had before it was made durable.
"""
from __future__ import annotations

import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_INTEGRATION_ROOT = os.path.dirname(_HERE)
_INTEGRATION_PARENT = os.path.dirname(_INTEGRATION_ROOT)
_REPO_ROOT = os.path.dirname(_INTEGRATION_PARENT)
# "memory" and "brain" both resolve directly from _REPO_ROOT now -- see
# test_memory_contract_for_sec.py's header comment for why the old
# components/memory and components/sam_brain_v2/sam_brain_v2 paths below
# were stale even before this pass.
for p in (_INTEGRATION_PARENT, _REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from memory import MemoryCore  # noqa: E402
from application.composition.cross_links_cortices import MemoryContractForProgrammingCortex  # noqa: E402
from application.composition.knowledge_graph import service as kg_service_module  # noqa: E402
from brain.knowledge_acquisition_mastery.models.graph import KnowledgeNode  # noqa: E402


def test_graph_survives_restart():
    kg_service_module._service_instance = None  # simulate a fresh process
    db_path = os.path.join(tempfile.mkdtemp(), "memory.db")

    mc1 = MemoryCore(db_path=db_path)
    mc1.initialize()
    contract1 = MemoryContractForProgrammingCortex(mc1)
    service1 = kg_service_module.initialise(memory_contract=contract1)
    service1.store_concept(KnowledgeNode(label="asyncio", topic="python", mastery_score=0.6))
    assert service1.persist() is True
    mc1.shutdown()

    kg_service_module._service_instance = None  # simulate the actual restart
    mc2 = MemoryCore(db_path=db_path)
    mc2.initialize()
    contract2 = MemoryContractForProgrammingCortex(mc2)
    service2 = kg_service_module.initialise(memory_contract=contract2)
    node = service2.query_concept("asyncio")
    assert node is not None
    assert node.topic == "python"
    assert node.mastery_score == 0.6
    mc2.shutdown()
    kg_service_module._service_instance = None  # don't leak into other tests


def test_without_contract_stays_in_process_only():
    kg_service_module._service_instance = None
    service = kg_service_module.initialise()
    assert service.persist() is False  # no contract given -- nothing to persist to
    kg_service_module._service_instance = None


if __name__ == "__main__":
    test_graph_survives_restart()
    test_without_contract_stays_in_process_only()
    print("All tests passed.")
