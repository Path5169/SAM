"""
skill_system/parser.py

Turns one SKILL.md file's text into a SkillDescriptor. Pure function of
(text, skill_id, source_path) -> SkillDescriptor -- no filesystem walking
here, that's discovery.py's job, matching how plugin_system separates
"load one descriptor from one file" (its _load_descriptor) from "walk a
directory" (discover_plugins).

Frontmatter uses PyYAML, already a core dependency
(config/dependencies/requirements-core.txt) for SAM's own config files,
so this adds no new dependency.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from .descriptor import SkillDescriptor, SkillMetadata
from .errors import SkillLoadError, SkillValidationError

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?\n)---\s*\n?(.*)\Z", re.DOTALL)


def parse_skill_markdown(text: str, *, skill_id: str, source_path: Path | None = None) -> SkillDescriptor:
    """Parses SKILL.md content into a SkillDescriptor.

    Raises SkillLoadError for malformed frontmatter (not valid YAML, not a
    mapping, missing --- delimiters) and SkillValidationError (via
    SkillDescriptor's own __post_init__) for a structurally-present-but-
    invalid descriptor (bad id, empty description, ...). Callers that want
    "log and skip this one bad skill, keep loading the rest" (discovery.py)
    should catch SkillError, the common base of both.
    """
    match = _FRONTMATTER_RE.match(text)
    if not match:
        raise SkillLoadError(
            f"skill {skill_id!r}: SKILL.md must start with a '---' delimited "
            "YAML frontmatter block followed by the instructions body"
        )
    raw_frontmatter, body = match.group(1), match.group(2)

    try:
        frontmatter: Any = yaml.safe_load(raw_frontmatter)
    except yaml.YAMLError as exc:
        raise SkillLoadError(f"skill {skill_id!r}: frontmatter is not valid YAML: {exc}") from exc

    if frontmatter is None:
        frontmatter = {}
    if not isinstance(frontmatter, dict):
        raise SkillLoadError(f"skill {skill_id!r}: frontmatter must be a YAML mapping, got {type(frontmatter).__name__}")

    name = str(frontmatter.get("name") or skill_id)
    description = frontmatter.get("description")
    if description is None:
        raise SkillLoadError(f"skill {skill_id!r}: frontmatter is missing required field 'description'")

    triggers = _as_str_tuple(frontmatter.get("triggers"), field_name="triggers", skill_id=skill_id)
    allowed_tools = _as_str_tuple(frontmatter.get("allowed_tools"), field_name="allowed_tools", skill_id=skill_id)
    resources = _as_str_tuple(frontmatter.get("resources"), field_name="resources", skill_id=skill_id)

    metadata = SkillMetadata(
        name=name,
        description=str(description),
        version=str(frontmatter.get("version", "0.0.0")),
        author=str(frontmatter.get("author", "")),
    )

    try:
        return SkillDescriptor(
            id=skill_id,
            metadata=metadata,
            instructions=body.strip(),
            triggers=triggers,
            allowed_tools=allowed_tools,
            resources=resources,
            source_path=source_path,
        )
    except SkillValidationError:
        raise  # already specific and correctly typed -- don't rewrap


def _as_str_tuple(value: Any, *, field_name: str, skill_id: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        # Allow a comma-separated shorthand ("pdf, form, fill out") as
        # well as a proper YAML list -- authors hand-writing SKILL.md
        # frontmatter will do both.
        return tuple(part.strip() for part in value.split(",") if part.strip())
    if isinstance(value, (list, tuple)):
        if not all(isinstance(v, str) for v in value):
            raise SkillLoadError(f"skill {skill_id!r}: frontmatter field {field_name!r} must be a list of strings")
        return tuple(value)
    raise SkillLoadError(f"skill {skill_id!r}: frontmatter field {field_name!r} must be a string or list of strings")
