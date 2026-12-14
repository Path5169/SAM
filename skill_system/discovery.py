"""
skill_system/discovery.py

Finds skill directories on disk and loads their SkillDescriptor. Mirrors
plugin_system.discovery's shape deliberately (one subdirectory per skill,
multiple search roots, later root's duplicate id loses, one bad skill
never blocks the rest) so the two discovery mechanisms stay easy to
reason about side by side -- but walks for SKILL.md instead of plugin.py,
and there is no import step: a skill is data (markdown + frontmatter),
never executed.

Directory shape:

    <skills_dir>/
        pdf_forms/
            SKILL.md
            reference.pdf        <- optional supporting files, listed in
                                     the skill's `resources` frontmatter
                                     field so callers know they exist
        spreadsheet_review/
            SKILL.md
        ...

Where skills_dir comes from: config.app_paths.skills_dir() (dev mode:
<repo root>/skills; a future frozen build: a per-user directory OUTSIDE
the executable, same reasoning as plugins_dir()). This module just walks
whatever directory it's given.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

from .descriptor import SkillDescriptor
from .errors import SkillError
from .parser import parse_skill_markdown

_log = logging.getLogger("sam.skill_system.discovery")

SKILL_FILENAME = "SKILL.md"


def discover_skills(skills_dir: Path | str | Iterable[Path | str]) -> list[SkillDescriptor]:
    """Scans skills_dir for subdirectories containing SKILL.md and returns
    every successfully-loaded SkillDescriptor. A single bad skill (missing
    frontmatter, invalid YAML, bad id) is logged and skipped -- one
    malformed or maliciously-crafted skill must never prevent every other
    skill (or SAM itself) from starting, same "degrade honestly, don't
    cascade-fail" convention plugin_system.discovery.discover_plugins and
    scheduler_system's psutil-absent handling both follow.

    Accepts one directory for the common case, or multiple search roots
    for a packaged build (bundled default skills alongside user-installed
    ones, in <data_root()>/skills). Earlier roots win on duplicate id,
    same precedence rule discover_plugins uses.
    """
    roots = [Path(skills_dir)] if isinstance(skills_dir, (str, Path)) else [Path(p) for p in skills_dir]
    descriptors: list[SkillDescriptor] = []
    seen_ids: set[str] = set()

    for root in roots:
        if not root.is_dir():
            _log.info("skill_system: skills dir %s does not exist -- skipped", root)
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name.startswith((".", "_")):
                continue
            descriptor = load_skill_dir(entry)
            if descriptor is None:
                continue
            if descriptor.id in seen_ids:
                _log.warning(
                    "skill_system: duplicate skill id %r found under %s -- earlier search root wins",
                    descriptor.id, root,
                )
                continue
            seen_ids.add(descriptor.id)
            descriptors.append(descriptor)

    return descriptors


def load_skill_dir(entry: Path) -> SkillDescriptor | None:
    """Loads a single skill directory. Returns None (after logging) rather
    than raising, so discover_skills' "one bad skill, log and skip" loop
    stays a one-liner -- callers that DO want the exception (e.g. the
    installer validating a freshly-unzipped skill before committing it)
    should call parse_skill_markdown directly instead of this function.
    """
    skill_file = entry / SKILL_FILENAME
    if not skill_file.is_file():
        return None
    try:
        text = skill_file.read_text(encoding="utf-8")
    except OSError as exc:
        _log.exception("skill_system: failed to read %s -- skipped (%s)", skill_file, exc)
        return None
    try:
        return parse_skill_markdown(text, skill_id=entry.name, source_path=entry)
    except SkillError:
        _log.exception("skill_system: failed to load skill from %s -- skipped", skill_file)
        return None
