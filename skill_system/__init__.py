"""
skill_system: Claude-Skills-style, zip-uploadable instruction packages
for SAM.

A skill is a directory with a SKILL.md (YAML frontmatter + markdown
instructions), matched against the user's query and injected into the
model's context when relevant. Unlike plugin_system, a skill is never
executed and never registers a tool -- see descriptor.py's module
docstring for the full "skill vs. plugin" boundary, and
docs/skills/SKILLS.md for usage and wiring instructions.

Typical usage:

    from skill_system.bootstrap import bootstrap_skills

    manager = bootstrap_skills()
    manager.install_from_zip("/path/to/uploaded_skill.zip")
    context = manager.get_context_for_query("fill out this PDF form")
"""
from __future__ import annotations

from .descriptor import SkillDescriptor, SkillMetadata
from .errors import (
    SkillError,
    SkillInstallError,
    SkillLoadError,
    SkillNotFoundError,
    SkillValidationError,
)
from .manager import SkillManager, SkillRecord, render_skill_context
from .matcher import SkillMatch, SkillMatcher

__all__ = [
    "SkillDescriptor",
    "SkillMetadata",
    "SkillError",
    "SkillInstallError",
    "SkillLoadError",
    "SkillNotFoundError",
    "SkillValidationError",
    "SkillManager",
    "SkillRecord",
    "render_skill_context",
    "SkillMatch",
    "SkillMatcher",
]
