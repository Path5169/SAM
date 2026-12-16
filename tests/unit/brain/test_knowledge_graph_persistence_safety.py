"""Regression for audit BUG-011: knowledge-graph persistence must not lose data silently.

Before: _load() swallowed every error (corrupt file -> silent empty graph) and save()
overwrote the file non-atomically, so shutdown replaced a recoverable file with an
empty one and a crash mid-write truncated it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.knowledge.knowledge_graph import KnowledgeGraph


def test_round_trip_preserves_nodes_and_edges(tmp_path: Path) -> None:
    path = tmp_path / "kg.json"
    kg = KnowledgeGraph(persist_path=path)
    kg.add_node(id="a", label="A")
    kg.add_node(id="b", label="B")
    kg.add_edge("a", "uses", "b")
    kg.save()

    reloaded = KnowledgeGraph(persist_path=path)
    assert reloaded.get_stats()["total_nodes"] == 2
    assert reloaded.get_stats()["total_edges"] == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_corrupt_file_is_preserved_not_overwritten(tmp_path: Path, caplog) -> None:
    path = tmp_path / "kg.json"
    corrupt = '{"nodes": [{"id": "a"}, '  # truncated JSON, as left by a crash mid-write
    path.write_text(corrupt, encoding="utf-8")

    with caplog.at_level("WARNING", logger="sam.knowledge_graph"):
        kg = KnowledgeGraph(persist_path=path)

    assert kg.get_stats()["total_nodes"] == 0
    backups = list(tmp_path.glob("kg.json.corrupt-*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == corrupt
    assert any("could not be loaded" in r.message for r in caplog.records)

    # The shutdown save() that follows must write a fresh file, leaving the backup intact.
    kg.save()
    assert backups[0].read_text(encoding="utf-8") == corrupt
    assert json.loads(path.read_text(encoding="utf-8"))["nodes"] == []


def test_bad_record_does_not_leave_half_loaded_graph(tmp_path: Path) -> None:
    path = tmp_path / "kg.json"
    path.write_text(
        json.dumps({"nodes": [{"id": "ok"}, {"type": "missing-id"}], "edges": []}),
        encoding="utf-8",
    )
    kg = KnowledgeGraph(persist_path=path)
    assert kg.get_stats()["total_nodes"] == 0
    assert len(list(tmp_path.glob("kg.json.corrupt-*"))) == 1


def test_failed_save_leaves_existing_file_intact(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "kg.json"
    kg = KnowledgeGraph(persist_path=path)
    kg.add_node(id="keep")
    kg.save()
    before = path.read_text(encoding="utf-8")

    kg.add_node(id="new")

    import brain.knowledge.knowledge_graph as mod

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(mod.os, "replace", boom)
    with pytest.raises(OSError):
        kg.save()
    assert path.read_text(encoding="utf-8") == before
