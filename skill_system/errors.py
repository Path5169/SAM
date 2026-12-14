"""skill_system.errors: exception hierarchy for skill parsing,
discovery, installation, and matching. Mirrors plugin_system.errors'
convention (itself mirroring component_registry.ComponentRegistryError):
fail loud and specific, name the skill id and the exact edge that
broke, never swallow into a generic exception three layers down.
"""
from __future__ import annotations


class SkillError(Exception):
    """Base class for every exception this package raises."""


class SkillValidationError(SkillError):
    """A SKILL.md's frontmatter or body failed structural validation
    (missing required field, bad id, empty instructions, ...)."""


class SkillLoadError(SkillError):
    """A skill directory exists but its SKILL.md could not be read or
    parsed (I/O error, malformed frontmatter, ...)."""


class SkillInstallError(SkillError):
    """A zip upload could not be installed as a skill -- not a zip,
    zip-slip / path-traversal attempt, no SKILL.md found inside,
    duplicate id without an explicit overwrite, oversized payload."""


class SkillNotFoundError(SkillError):
    """Requested skill id isn't registered."""
