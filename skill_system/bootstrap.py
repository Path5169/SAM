"""
skill_system/bootstrap.py

Single entry point for turning the skill system on, matching
plugin_system.bootstrap.bootstrap_plugins' own "one function, call it
once" shape for the same reason: isolated, reviewable, trivially
revertible wiring rather than hand-editing compose.py/main.py's existing
boot sequence directly.

    from skill_system.bootstrap import bootstrap_skills

    skill_manager = bootstrap_skills()   # uses config.app_paths.skills_dir()
    # ... later, per turn, in whatever builds the context dict passed to
    # Brain.think() / ResponseBuilder.build():
    skill_context = skill_manager.get_context_for_query(user_input)
    if skill_context:
        context["skills"] = skill_context

Not yet wired into application/composition/compose_tiers.py -- that's a
one-line addition left to SAM's maintainer (see docs/skills/SKILLS.md),
same "prove the mechanism against something real first" discipline
plugin_system's own docs describe for PluginManager. This module is
usable standalone today (call bootstrap_skills() from anywhere) whether
or not that wiring lands.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .manager import SkillManager


def bootstrap_skills(skills_dir: Optional[Path | str] = None) -> SkillManager:
    """Builds a SkillManager and loads whatever is currently in
    skills_dir. Falls back to config.app_paths.skills_dir() if not given
    explicitly, so callers inside SAM's own boot sequence don't need to
    know the path resolution rules -- callers outside it (tests, a
    standalone script) can pass any directory.
    """
    if skills_dir is None:
        from config.app_paths import skills_dir as resolve_skills_dir
        skills_dir = resolve_skills_dir()

    manager = SkillManager(skills_dir=skills_dir)
    manager.refresh()
    return manager
