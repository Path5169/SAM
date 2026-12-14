from __future__ import annotations

from pathlib import Path

from skill_system.discovery import discover_skills, load_skill_dir


def _write_skill(root: Path, skill_id: str, *, description: str = "does a thing", body: str = "instructions here") -> Path:
    d = root / skill_id
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\ndescription: {description}\n---\n{body}\n", encoding="utf-8"
    )
    return d


def test_discovers_skills_in_directory(tmp_path):
    _write_skill(tmp_path, "alpha")
    _write_skill(tmp_path, "beta")
    (tmp_path / "not_a_skill").mkdir()  # no SKILL.md -- must be skipped
    (tmp_path / ".hidden").mkdir()

    descriptors = discover_skills(tmp_path)
    ids = sorted(d.id for d in descriptors)
    assert ids == ["alpha", "beta"]


def test_missing_directory_returns_empty(tmp_path):
    assert discover_skills(tmp_path / "does_not_exist") == []


def test_bad_skill_is_skipped_not_fatal(tmp_path):
    _write_skill(tmp_path, "good")
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "SKILL.md").write_text("not even frontmatter", encoding="utf-8")

    descriptors = discover_skills(tmp_path)
    assert [d.id for d in descriptors] == ["good"]


def test_multiple_roots_first_wins_on_duplicate(tmp_path):
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    _write_skill(root_a, "dup", description="from a")
    _write_skill(root_b, "dup", description="from b")

    descriptors = discover_skills([root_a, root_b])
    assert len(descriptors) == 1
    assert descriptors[0].description == "from a"


def test_load_skill_dir_returns_none_without_skill_md(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    assert load_skill_dir(d) is None
