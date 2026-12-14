from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from skill_system.errors import SkillNotFoundError
from skill_system.manager import SkillManager

SKILL_MD = "---\ndescription: fills out pdf forms when asked\ntriggers: [pdf, form]\n---\nFill the form carefully.\n"


def _write_skill(root: Path, skill_id: str, description: str = "does a thing") -> None:
    d = root / skill_id
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\ndescription: {description}\n---\nbody\n", encoding="utf-8")


def test_refresh_loads_skills_from_disk(tmp_path):
    _write_skill(tmp_path, "alpha")
    manager = SkillManager(skills_dir=tmp_path)

    ids = manager.refresh()

    assert ids == ["alpha"]
    assert len(manager.list_skills()) == 1


def test_new_skills_default_enabled(tmp_path):
    _write_skill(tmp_path, "alpha")
    manager = SkillManager(skills_dir=tmp_path)
    manager.refresh()

    assert manager.list_skills()[0].enabled is True


def test_disable_excludes_from_matching(tmp_path):
    (tmp_path / "pdf_forms").mkdir()
    (tmp_path / "pdf_forms" / "SKILL.md").write_text(SKILL_MD, encoding="utf-8")
    manager = SkillManager(skills_dir=tmp_path)
    manager.refresh()

    manager.disable("pdf_forms")

    assert manager.get_relevant_skills("fill out this pdf form", min_score=0.0) == []


def test_enable_disable_unknown_skill_raises(tmp_path):
    manager = SkillManager(skills_dir=tmp_path)
    manager.refresh()
    with pytest.raises(SkillNotFoundError):
        manager.enable("nope")
    with pytest.raises(SkillNotFoundError):
        manager.disable("nope")


def test_refresh_preserves_enabled_state(tmp_path):
    _write_skill(tmp_path, "alpha")
    manager = SkillManager(skills_dir=tmp_path)
    manager.refresh()
    manager.disable("alpha")

    manager.refresh()

    assert manager.list_skills()[0].enabled is False


def test_get_context_for_query_returns_none_when_nothing_matches(tmp_path):
    _write_skill(tmp_path, "weather", description="checks the weather forecast")
    manager = SkillManager(skills_dir=tmp_path)
    manager.refresh()

    assert manager.get_context_for_query("completely unrelated banana question", min_score=0.99) is None


def test_get_context_for_query_renders_matched_skill_body(tmp_path):
    (tmp_path / "pdf_forms").mkdir()
    (tmp_path / "pdf_forms" / "SKILL.md").write_text(SKILL_MD, encoding="utf-8")
    manager = SkillManager(skills_dir=tmp_path)
    manager.refresh()

    context = manager.get_context_for_query("please fill out this pdf form", min_score=0.0)

    assert context is not None
    assert "Fill the form carefully." in context
    assert "### Skill:" in context


def test_install_from_zip_makes_skill_immediately_usable(tmp_path):
    skills_dir = tmp_path / "skills"
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    zip_path = upload_dir / "pdf_forms.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("pdf_forms/SKILL.md", SKILL_MD)

    manager = SkillManager(skills_dir=skills_dir)
    manager.refresh()
    assert manager.list_skills() == []

    manager.install_from_zip(zip_path)

    assert [r.descriptor.id for r in manager.list_skills()] == ["pdf_forms"]
    assert manager.get_context_for_query("fill out a pdf form", min_score=0.0) is not None


def test_uninstall_removes_from_manager_and_disk(tmp_path):
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "alpha")
    manager = SkillManager(skills_dir=skills_dir)
    manager.refresh()

    assert manager.uninstall("alpha") is True
    assert manager.list_skills() == []
    assert not (skills_dir / "alpha").exists()
