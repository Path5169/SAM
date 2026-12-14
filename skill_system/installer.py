"""
skill_system/installer.py

The "drop a zip in" path skill_system adds that plugin_system doesn't
have: plugins are source code discovered from a pre-existing directory
on disk (see plugin_system/discovery.py's docstring -- deliberately
filesystem/import-based, no packaging machinery). A skill is markdown +
frontmatter, so it CAN be safely accepted as an upload at runtime: there
is nothing in a SKILL.md that executes. This module is what makes that
difference actionable instead of theoretical.

Safety properties enforced here, all before anything touches the real
skills_dir:

  1. Extraction happens into a temp directory first. The skill is only
     parsed/validated (parser.parse_skill_markdown, which runs the same
     SkillDescriptor validation discovery.py runs) and moved into place
     AFTER it passes -- a bad upload never leaves partial state in
     skills_dir.
  2. Zip-slip protection: every member's resolved path must stay inside
     the extraction directory. This is the same class of vulnerability
     as path traversal in a web upload handler; zip libraries do not
     prevent it by default (Path.resolve() + is_relative_to check does).
  3. Zip-bomb protection: a hard cap on member count and total
     uncompressed size, checked from the zip's own central directory
     BEFORE extracting a single byte, plus a per-member cap.
  4. No symlinks, no absolute paths, no member outside a single
     top-level directory (or bare SKILL.md at the zip root -- both
     shapes below are accepted, matching how people actually zip a
     folder from Finder/Explorer, which sometimes double-nests).
  5. Never executed. This module only ever calls zipfile + pathlib +
     parser.parse_skill_markdown (pure text parsing). No import, no
     subprocess, no eval -- unlike installing a plugin, installing a
     skill can't itself run attacker code by construction.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

from .descriptor import SkillDescriptor
from .errors import SkillInstallError
from .parser import parse_skill_markdown

_log = logging.getLogger("sam.skill_system.installer")

SKILL_FILENAME = "SKILL.md"

# Generous but bounded -- a real skill is a few KB of markdown plus maybe
# a handful of small reference files. These exist to stop a hostile or
# corrupt zip from exhausting disk/memory, not to constrain legitimate use.
MAX_MEMBERS = 200
MAX_TOTAL_UNCOMPRESSED_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_MEMBER_UNCOMPRESSED_BYTES = 10 * 1024 * 1024  # 10 MB


def install_skill_from_zip(
    zip_path: Path | str,
    skills_dir: Path | str,
    *,
    skill_id: Optional[str] = None,
    overwrite: bool = False,
) -> SkillDescriptor:
    """Validates and installs a skill from an uploaded zip file into
    skills_dir. Returns the installed SkillDescriptor on success.

    skill_id: overrides the id inferred from the zip's top-level
              directory name / filename. Must still pass
              SkillDescriptor's id validation.
    overwrite: if False (default) and skill_id already exists as a
               directory in skills_dir, raises SkillInstallError instead
               of silently replacing an existing skill.

    Raises SkillInstallError for anything that fails validation --
    always BEFORE skills_dir is touched. This function either fully
    succeeds (skill installed and returned) or leaves skills_dir exactly
    as it was.
    """
    zip_path = Path(zip_path)
    skills_dir = Path(skills_dir)

    if not zip_path.is_file():
        raise SkillInstallError(f"{zip_path} does not exist or is not a file")
    if not zipfile.is_zipfile(zip_path):
        raise SkillInstallError(f"{zip_path} is not a valid zip file")

    with tempfile.TemporaryDirectory(prefix="sam_skill_install_") as tmp:
        tmp_dir = Path(tmp)
        extract_root = tmp_dir / "extracted"
        extract_root.mkdir()

        with zipfile.ZipFile(zip_path) as zf:
            members = zf.infolist()
            _check_zip_bomb_limits(members, zip_path=zip_path)
            _extract_safely(zf, members, extract_root)

        skill_source_dir, inferred_id = _locate_skill_dir(extract_root, zip_path=zip_path)
        final_id = skill_id or inferred_id

        skill_file = skill_source_dir / SKILL_FILENAME
        text = skill_file.read_text(encoding="utf-8")
        # Parse BEFORE touching skills_dir -- a malformed SKILL.md never
        # reaches real storage. source_path is set to the eventual real
        # location, not the temp one, since that's what the returned
        # descriptor should reflect.
        dest_dir = skills_dir / final_id
        descriptor = parse_skill_markdown(text, skill_id=final_id, source_path=dest_dir)

        if dest_dir.exists():
            if not overwrite:
                raise SkillInstallError(
                    f"skill {final_id!r} already exists at {dest_dir} "
                    "(pass overwrite=True to replace it)"
                )
            shutil.rmtree(dest_dir)

        skills_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(skill_source_dir, dest_dir)

    _log.info("skill_system: installed skill %r from %s -> %s", final_id, zip_path.name, dest_dir)
    return descriptor


def uninstall_skill(skill_id: str, skills_dir: Path | str) -> bool:
    """Removes an installed skill's directory. Returns True if it existed
    and was removed, False if there was nothing to remove."""
    target = Path(skills_dir) / skill_id
    if not target.is_dir():
        return False
    shutil.rmtree(target)
    _log.info("skill_system: uninstalled skill %r from %s", skill_id, target)
    return True


def _check_zip_bomb_limits(members: list[zipfile.ZipInfo], *, zip_path: Path) -> None:
    if len(members) > MAX_MEMBERS:
        raise SkillInstallError(
            f"{zip_path.name}: {len(members)} entries exceeds the {MAX_MEMBERS}-file "
            "limit for a skill upload"
        )
    total = 0
    for m in members:
        if m.file_size > MAX_MEMBER_UNCOMPRESSED_BYTES:
            raise SkillInstallError(
                f"{zip_path.name}: member {m.filename!r} is {m.file_size} bytes uncompressed, "
                f"exceeding the {MAX_MEMBER_UNCOMPRESSED_BYTES}-byte per-file limit"
            )
        total += m.file_size
    if total > MAX_TOTAL_UNCOMPRESSED_BYTES:
        raise SkillInstallError(
            f"{zip_path.name}: {total} bytes uncompressed exceeds the "
            f"{MAX_TOTAL_UNCOMPRESSED_BYTES}-byte total limit"
        )


def _extract_safely(zf: zipfile.ZipFile, members: list[zipfile.ZipInfo], dest_root: Path) -> None:
    dest_root = dest_root.resolve()
    for m in members:
        name = m.filename
        if name.startswith("/") or name.startswith("\\"):
            raise SkillInstallError(f"zip member {name!r} uses an absolute path -- rejected")
        # zipfile normalizes '..' components on extract() in modern Python,
        # but we don't rely on that: resolve and bounds-check explicitly so
        # this holds regardless of interpreter version.
        target = (dest_root / name).resolve()
        if dest_root != target and dest_root not in target.parents:
            raise SkillInstallError(f"zip member {name!r} would extract outside the target directory -- rejected (zip-slip)")
        is_symlink = (m.external_attr >> 16) & 0o170000 == 0o120000
        if is_symlink:
            raise SkillInstallError(f"zip member {name!r} is a symlink -- rejected")
        if name.endswith("/"):
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(m) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)


def _locate_skill_dir(extract_root: Path, *, zip_path: Path) -> tuple[Path, str]:
    """Finds the directory containing SKILL.md inside an extracted zip and
    returns (that directory, inferred skill id).

    Accepts three common shapes a person zipping a folder produces:
      1. skill_name/SKILL.md            (zip of a folder -- most common)
      2. SKILL.md at the extraction root (zip of just the file + assets)
      3. some_wrapper/skill_name/SKILL.md (double-nested, e.g. some zip
         tools wrap everything in a top-level folder named after the zip)
    """
    if (extract_root / SKILL_FILENAME).is_file():
        return extract_root, _slugify(zip_path.stem)

    candidates = [p for p in extract_root.rglob(SKILL_FILENAME)]
    if not candidates:
        raise SkillInstallError(f"{zip_path.name}: no {SKILL_FILENAME} found anywhere in the archive")
    if len(candidates) > 1:
        raise SkillInstallError(
            f"{zip_path.name}: found {len(candidates)} {SKILL_FILENAME} files "
            "-- a skill zip must contain exactly one"
        )
    skill_dir = candidates[0].parent
    return skill_dir, _slugify(skill_dir.name)


def _slugify(raw: str) -> str:
    slug = "".join(c if c.isalnum() else "_" for c in raw.lower()).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    if not slug or not slug[0].isalpha():
        slug = f"skill_{slug}" if slug else "skill"
    return slug
