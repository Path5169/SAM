import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root, for `programming`, `memory`, `brain` (programming/ moved out of components/, biological-metaphor dissolution pass)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "integration"))

from programming.knowledge import EngineeringKnowledgeBase, KNOWLEDGE_KINDS


def test_record_persists_and_reloads_across_engine_instances():
    """Cross-instance persistence now goes through the shared memory
    contract (same one SEC uses), not a private JSONL file -- this is a
    real restart simulation: a fresh MemoryCore, a fresh contract, a
    fresh EngineeringKnowledgeBase, same db file."""
    from memory import MemoryCore
    from application.composition.cross_links_cortices import MemoryContractForProgrammingCortex

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "memory.db")
        repo = os.path.join(tmp, "repo")
        os.makedirs(repo, exist_ok=True)

        mc1 = MemoryCore(db_path=db_path)
        mc1.initialize()
        kb1 = EngineeringKnowledgeBase(memory_contract=MemoryContractForProgrammingCortex(mc1))
        kb1.record(repo, "successful_fix", "fixed login bug",
                    detail={"target_file": "auth.py"}, tags=["login", "auth"])
        mc1.shutdown()

        mc2 = MemoryCore(db_path=db_path)
        mc2.initialize()
        kb2 = EngineeringKnowledgeBase(memory_contract=MemoryContractForProgrammingCortex(mc2))
        items = kb2.retrieve(repo, "login", limit=5)
        assert len(items) == 1
        assert items[0].title == "fixed login bug"
        mc2.shutdown()


def test_without_contract_stays_in_process_only():
    """No memory_contract given (standalone CLI/benchmark use) -- a
    fresh instance must not see another instance's items, same as
    memory's own stores default to in-memory-only."""
    with tempfile.TemporaryDirectory() as tmp:
        kb1 = EngineeringKnowledgeBase()
        kb1.record(tmp, "successful_fix", "fixed login bug", tags=["login"])
        kb2 = EngineeringKnowledgeBase()
        assert kb2.retrieve(tmp, "login", limit=5) == []


def test_pattern_knowledge_is_visible_to_programming_experience_store():
    """The actual point of the migration: a pattern Programming Cortex
    records must be the *same record* SE Cortex's own pattern learning
    sees, not a parallel copy that merely looks similar."""
    from memory import MemoryCore
    from application.composition.cross_links_cortices import MemoryContractForProgrammingCortex
    from programming.experience import ExperienceStore

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "memory.db")
        mc = MemoryCore(db_path=db_path)
        mc.initialize()
        contract = MemoryContractForProgrammingCortex(mc)

        kb = EngineeringKnowledgeBase(memory_contract=contract)
        kb.record("/some/repo", "successful_fix", "lock pattern fixed a race condition",
                   tags=["asyncio", "lock"], confidence=0.75)

        found = ExperienceStore(contract).find_by_pattern(
            "successful_fix:lock pattern fixed a race condition"
        )
        assert found is not None
        assert found.confidence == 0.75
        assert found.occurrences == 1
        mc.shutdown()


def test_invalid_kind_falls_back_to_architectural_pattern():
    with tempfile.TemporaryDirectory() as tmp:
        kb = EngineeringKnowledgeBase()
        item = kb.record(tmp, "not_a_real_kind", "something", tags=["x"])
        assert item.kind == "architectural_pattern"


def test_retrieve_ranks_by_tag_overlap_and_confidence():
    with tempfile.TemporaryDirectory() as tmp:
        kb = EngineeringKnowledgeBase()
        kb.record(tmp, "coding_style", "low relevance", tags=["unrelated"], confidence=0.9)
        kb.record(tmp, "dependency_pitfall", "bcrypt missing",
                   detail={"missing_module": "bcrypt"}, tags=["bcrypt", "hash"], confidence=0.7)
        results = kb.retrieve(tmp, "hash a password with bcrypt", limit=5)
        assert results
        assert results[0].title == "bcrypt missing"


def test_retrieve_filters_by_kind():
    with tempfile.TemporaryDirectory() as tmp:
        kb = EngineeringKnowledgeBase()
        kb.record(tmp, "bug", "auth bug", tags=["auth"])
        kb.record(tmp, "successful_fix", "auth fix", tags=["auth"])
        results = kb.retrieve(tmp, "auth", kinds=["bug"], limit=5)
        assert len(results) == 1
        assert results[0].kind == "bug"


def test_retrieve_returns_empty_when_no_overlap():
    with tempfile.TemporaryDirectory() as tmp:
        kb = EngineeringKnowledgeBase()
        kb.record(tmp, "bug", "totally unrelated thing", tags=["zzz"])
        results = kb.retrieve(tmp, "authentication module", limit=5)
        assert results == []


def test_has_kind_is_idempotency_check():
    with tempfile.TemporaryDirectory() as tmp:
        kb = EngineeringKnowledgeBase()
        assert kb.has_kind(tmp, "coding_style") is False
        kb.record(tmp, "coding_style", "snake_case repo", tags=["snake_case"])
        assert kb.has_kind(tmp, "coding_style") is True


def test_stats_counts_by_kind():
    with tempfile.TemporaryDirectory() as tmp:
        kb = EngineeringKnowledgeBase()
        kb.record(tmp, "bug", "a", tags=["x"])
        kb.record(tmp, "bug", "b", tags=["x"])
        kb.record(tmp, "successful_fix", "c", tags=["x"])
        stats = kb.stats(tmp)
        assert stats["total_items"] == 3
        assert stats["by_kind"]["bug"] == 2
        assert stats["by_kind"]["successful_fix"] == 1


def test_all_mission_named_kinds_are_recordable():
    with tempfile.TemporaryDirectory() as tmp:
        kb = EngineeringKnowledgeBase()
        for kind in KNOWLEDGE_KINDS:
            item = kb.record(tmp, kind, f"sample {kind}", tags=["sample"])
            assert item.kind == kind


def test_fact_kind_knowledge_round_trips_losslessly_through_restart():
    """Pattern-kind restart persistence was already covered above; fact
    kinds (coding_style, dependency_pitfall, repository_convention) go
    through a different code path (_store_fact, not _store_pattern) and
    needed their own proof, not an assumption that the pattern-kind test
    covered them too."""
    from memory import MemoryCore
    from application.composition.cross_links_cortices import MemoryContractForProgrammingCortex

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "memory.db")
        repo = os.path.join(tmp, "repo")
        os.makedirs(repo, exist_ok=True)

        mc1 = MemoryCore(db_path=db_path)
        mc1.initialize()
        kb1 = EngineeringKnowledgeBase(memory_contract=MemoryContractForProgrammingCortex(mc1))
        kb1.record(repo, "coding_style", "this repository uses snake_case",
                    tags=["snake_case", "naming"], confidence=0.8)
        kb1.record(repo, "dependency_pitfall", "bcrypt is unavailable",
                    detail={"missing_module": "bcrypt"}, tags=["bcrypt"], confidence=0.9)
        mc1.shutdown()

        mc2 = MemoryCore(db_path=db_path)
        mc2.initialize()
        kb2 = EngineeringKnowledgeBase(memory_contract=MemoryContractForProgrammingCortex(mc2))
        style = kb2.retrieve(repo, "snake_case naming", kinds=["coding_style"], limit=5)
        pitfall = kb2.retrieve(repo, "bcrypt", kinds=["dependency_pitfall"], limit=5)
        assert len(style) == 1 and style[0].confidence == 0.8
        assert len(pitfall) == 1 and pitfall[0].detail.get("missing_module") == "bcrypt"
        mc2.shutdown()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
