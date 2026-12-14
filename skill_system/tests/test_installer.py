from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from skill_system.errors import SkillInstallError
from skill_system.installer import (
    MAX_MEMBER_UNCOMPRESSED_BYTES,
    install_skill_from_zip,
    uninstall_skill,
)

SKILL_MD = "---\ndescription: does a thing when asked\n---\nInstructions body.\n"


def _make_zip(path: Path, files: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return path


def test_install_folder_shaped_zip(tmp_path):
    zip_path = _make_zip(tmp_path / "upload.zip", {"my_skill/SKILL.md": SKILL_MD})
    skills_dir = tmp_path / "skills"

    descriptor = install_skill_from_zip(zip_path, skills_dir)

    assert descriptor.id == "my_skill"
    assert (skills_dir / "my_skill" / "SKILL.md").is_file()


def test_install_bare_skill_md_zip_uses_zip_stem_as_id(tmp_path):
    zip_path = _make_zip(tmp_path / "cool_skill.zip", {"SKILL.md": SKILL_MD})
    skills_dir = tmp_path / "skills"

    descriptor = install_skill_from_zip(zip_path, skills_dir)

    assert descriptor.id == "cool_skill"
    assert (skills_dir / "cool_skill" / "SKILL.md").is_file()


def test_install_with_resource_file(tmp_path):
    zip_path = _make_zip(
        tmp_path / "upload.zip",
        {"my_skill/SKILL.md": SKILL_MD, "my_skill/reference.txt": b"some reference data"},
    )
    skills_dir = tmp_path / "skills"

    install_skill_from_zip(zip_path, skills_dir)

    assert (skills_dir / "my_skill" / "reference.txt").read_bytes() == b"some reference data"


def test_explicit_skill_id_overrides_inferred(tmp_path):
    zip_path = _make_zip(tmp_path / "upload.zip", {"whatever/SKILL.md": SKILL_MD})
    skills_dir = tmp_path / "skills"

    descriptor = install_skill_from_zip(zip_path, skills_dir, skill_id="renamed")

    assert descriptor.id == "renamed"
    assert (skills_dir / "renamed" / "SKILL.md").is_file()
    assert not (skills_dir / "whatever").exists()


def test_duplicate_without_overwrite_rejected(tmp_path):
    zip_path = _make_zip(tmp_path / "upload.zip", {"my_skill/SKILL.md": SKILL_MD})
    skills_dir = tmp_path / "skills"
    install_skill_from_zip(zip_path, skills_dir)

    with pytest.raises(SkillInstallError):
        install_skill_from_zip(zip_path, skills_dir)


def test_duplicate_with_overwrite_replaces(tmp_path):
    zip_path = _make_zip(tmp_path / "upload.zip", {"my_skill/SKILL.md": SKILL_MD})
    skills_dir = tmp_path / "skills"
    install_skill_from_zip(zip_path, skills_dir)

    zip_path2 = _make_zip(
        tmp_path / "upload2.zip",
        {"my_skill/SKILL.md": "---\ndescription: updated version\n---\nnew body\n"},
    )
    descriptor = install_skill_from_zip(zip_path2, skills_dir, skill_id="my_skill", overwrite=True)

    assert descriptor.description == "updated version"


def test_not_a_zip_rejected(tmp_path):
    fake = tmp_path / "not_a_zip.zip"
    fake.write_text("hello")
    with pytest.raises(SkillInstallError):
        install_skill_from_zip(fake, tmp_path / "skills")


def test_missing_skill_md_rejected(tmp_path):
    zip_path = _make_zip(tmp_path / "upload.zip", {"my_skill/readme.txt": b"no skill here"})
    with pytest.raises(SkillInstallError):
        install_skill_from_zip(zip_path, tmp_path / "skills")


def test_multiple_skill_md_rejected(tmp_path):
    zip_path = _make_zip(
        tmp_path / "upload.zip",
        {"a/SKILL.md": SKILL_MD, "b/SKILL.md": SKILL_MD},
    )
    with pytest.raises(SkillInstallError):
        install_skill_from_zip(zip_path, tmp_path / "skills")


def test_malformed_skill_md_leaves_skills_dir_untouched(tmp_path):
    zip_path = _make_zip(tmp_path / "upload.zip", {"my_skill/SKILL.md": "not frontmatter at all"})
    skills_dir = tmp_path / "skills"

    with pytest.raises(Exception):
        install_skill_from_zip(zip_path, skills_dir)

    assert not skills_dir.exists() or not any(skills_dir.iterdir())


def test_zip_slip_path_traversal_rejected(tmp_path):
    zip_path = tmp_path / "evil.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("my_skill/SKILL.md", SKILL_MD)
        zf.writestr("../../etc/evil.txt", "pwned")

    skills_dir = tmp_path / "skills"
    with pytest.raises(SkillInstallError):
        install_skill_from_zip(zip_path, skills_dir)

    # Confirm nothing escaped anywhere near the intended tree.
    assert not (tmp_path.parent.parent / "etc" / "evil.txt").exists()


def test_absolute_path_member_rejected(tmp_path):
    zip_path = tmp_path / "evil.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("my_skill/SKILL.md", SKILL_MD)
        zf.writestr("/etc/evil.txt", "pwned")

    with pytest.raises(SkillInstallError):
        install_skill_from_zip(zip_path, tmp_path / "skills")


def test_oversized_member_rejected(tmp_path):
    zip_path = tmp_path / "big.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("my_skill/SKILL.md", SKILL_MD)
        zf.writestr("my_skill/huge.bin", b"0" * (MAX_MEMBER_UNCOMPRESSED_BYTES + 1))

    with pytest.raises(SkillInstallError):
        install_skill_from_zip(zip_path, tmp_path / "skills")


def test_too_many_members_rejected(tmp_path):
    zip_path = tmp_path / "many.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("my_skill/SKILL.md", SKILL_MD)
        for i in range(500):
            zf.writestr(f"my_skill/file_{i}.txt", "x")

    with pytest.raises(SkillInstallError):
        install_skill_from_zip(zip_path, tmp_path / "skills")


def test_nonexistent_zip_path_rejected(tmp_path):
    with pytest.raises(SkillInstallError):
        install_skill_from_zip(tmp_path / "does_not_exist.zip", tmp_path / "skills")


def test_uninstall_removes_directory(tmp_path):
    zip_path = _make_zip(tmp_path / "upload.zip", {"my_skill/SKILL.md": SKILL_MD})
    skills_dir = tmp_path / "skills"
    install_skill_from_zip(zip_path, skills_dir)

    assert uninstall_skill("my_skill", skills_dir) is True
    assert not (skills_dir / "my_skill").exists()
    assert uninstall_skill("my_skill", skills_dir) is False
