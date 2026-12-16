import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.repository_model import RepositoryUnderstandingEngine


def _write(tmp, rel, content):
    full = os.path.join(tmp, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as f:
        f.write(content)


def test_second_call_with_no_changes_returns_cached_model_without_reparsing():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def f():\n    pass\n")
        m1 = engine.get_or_build(tmp)
        m2 = engine.get_or_build(tmp)
        assert m1 is m2
        stats = engine.cache_stats(tmp)
        assert stats["rebuilds"] == 1
        assert stats["hits"] == 1


def test_changing_a_file_triggers_rebuild_not_silent_staleness():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def f():\n    pass\n")
        m1 = engine.get_or_build(tmp)
        assert "f" in m1.ownership_graph
        time.sleep(0.01)
        _write(tmp, "m.py", "def f():\n    pass\n\ndef g():\n    pass\n")
        m2 = engine.get_or_build(tmp)
        assert m1 is not m2
        assert "g" in m2.ownership_graph
        stats = engine.cache_stats(tmp)
        assert stats["rebuilds"] == 2


def test_force_rebuild_ignores_fingerprint_match():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def f():\n    pass\n")
        engine.get_or_build(tmp)
        engine.get_or_build(tmp, force=True)
        stats = engine.cache_stats(tmp)
        assert stats["rebuilds"] == 2


def test_invalidate_clears_cache_entry():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "m.py", "def f():\n    pass\n")
        engine.get_or_build(tmp)
        engine.invalidate(tmp)
        assert engine.cache_stats(tmp) is None


def test_who_owns_and_trace_navigation():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "auth.py",
               "def login():\n    return authenticate()\n\n"
               "def authenticate():\n    return True\n")
        assert engine.who_owns(tmp, "authenticate") == "auth.py"
        trace = engine.trace(tmp, "login")
        assert "auth.authenticate" in trace


def test_find_every_matches_keyword_across_repo():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "x.py", "class RedisCache:\n    pass\n")
        _write(tmp, "y.py", "def local_cache_lookup():\n    pass\n")
        results = engine.find_every(tmp, "cache")
        names = {name for _, name in results}
        assert "RedisCache" in names
        assert "local_cache_lookup" in names


def test_who_implements_navigation():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "iface.py", "class Repository:\n    pass\n\nclass SqlRepository(Repository):\n    pass\n")
        assert engine.who_implements(tmp, "Repository") == ["iface.SqlRepository"]


def test_persist_summary_to_knowledge_graph_calls_expected_methods():
    engine = RepositoryUnderstandingEngine()
    calls = {"stored": [], "linked": []}

    class FakeKG:
        def store_concept_from_dict(self, label, **kwargs):
            calls["stored"].append((label, kwargs))

        def link_concepts_by_label(self, source, target, **kwargs):
            calls["linked"].append((source, target))

    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "top.py", "def f():\n    pass\n")
        ok = engine.persist_summary_to_knowledge_graph(tmp, FakeKG())
        assert ok is True
        assert len(calls["stored"]) == 1
        assert calls["stored"][0][0] == f"repository_model:{tmp}"
        assert calls["linked"]


def test_persist_summary_is_safe_no_op_when_kg_lacks_methods():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "top.py", "def f():\n    pass\n")
        ok = engine.persist_summary_to_knowledge_graph(tmp, object())
        assert ok is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
