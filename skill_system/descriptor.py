"""
skill_system/descriptor.py

The declarative contract every SAM skill implements: a directory containing
a SKILL.md file that SkillDescriptor.from_markdown() turns into this
dataclass. Deliberately modeled on plugin_system.descriptor.PluginDescriptor
for the parts that overlap (id format, metadata, validation-at-construction
philosophy) but is NOT a PluginDescriptor -- a skill is instructions
injected into the model's context, not code that registers tools into
ToolRegistry. See docs/skills/SKILLS.md for the full "skill vs. plugin"
distinction.

SKILL.md shape (YAML frontmatter + markdown body), matching the format
Claude's own Skills feature uses so existing SKILL.md files are portable
into SAM without rewriting:

    ---
    name: pdf-forms
    description: Fill and flatten PDF forms. Use when the user asks to
      fill out, complete, or submit a PDF form.
    version: 1.0.0
    triggers: [pdf, form, fill out, flatten]
    author: optional
    allowed_tools: [terminal.run, fs.read, fs.write]
    ---
    # PDF Forms

    ## When to use this skill
    ...instructions in the model's own words...

`description` is what SkillMatcher scores a query against (same role
Claude's skill descriptions play: it's the thing that decides whether the
skill is even considered, so it should read like a trigger condition, not
a title). `triggers` is an optional explicit keyword list layered on top,
for when a skill's activation should not depend entirely on
embedding/keyword similarity to free-form prose.

`allowed_tools` is optional and additive-only: if present, it is advisory
metadata a caller MAY use to scope which real SAM tools a skill's
instructions are permitted to reference (e.g. surfaced to the executive
loop's tool-selection step). skill_system itself never grants tool access
-- it has no relationship to agent_system.ToolRegistry at all. That
boundary is deliberate: unlike a plugin, installing a skill (even from an
untrusted zip) can never, by construction, grant new capabilities SAM
didn't already have. Worst case it adds bad instructions to a prompt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .errors import SkillValidationError

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_MAX_ID_LEN = 64
_MAX_DESCRIPTION_LEN = 1024


@dataclass(frozen=True)
class SkillMetadata:
    name: str
    description: str
    version: str = "0.0.0"
    author: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise SkillValidationError("SkillMetadata.name must be non-empty")
        if not self.description or not self.description.strip():
            raise SkillValidationError("SkillMetadata.description must be non-empty")
        if len(self.description) > _MAX_DESCRIPTION_LEN:
            raise SkillValidationError(
                f"SkillMetadata.description exceeds {_MAX_DESCRIPTION_LEN} chars "
                f"({len(self.description)}) -- keep it trigger-condition-sized, "
                "put the rest in the SKILL.md body"
            )


@dataclass(frozen=True)
class SkillDescriptor:
    """A single loaded skill. Immutable once constructed -- exactly like
    PluginDescriptor, state (enabled/disabled, install time, source) lives
    in SkillManager's SkillRecord, not here.
    """

    id: str
    metadata: SkillMetadata
    instructions: str
    triggers: tuple[str, ...] = field(default_factory=tuple)
    allowed_tools: tuple[str, ...] = field(default_factory=tuple)
    resources: tuple[str, ...] = field(default_factory=tuple)
    source_path: Optional[Path] = None

    def __post_init__(self) -> None:
        if not _ID_RE.match(self.id or ""):
            raise SkillValidationError(
                f"skill id {self.id!r} must match {_ID_RE.pattern} "
                "(lowercase, starts with a letter, letters/digits/underscore only) "
                "-- same convention as plugin ids and directory names"
            )
        if len(self.id) > _MAX_ID_LEN:
            raise SkillValidationError(f"skill id {self.id!r} exceeds {_MAX_ID_LEN} chars")
        if not self.instructions or not self.instructions.strip():
            raise SkillValidationError(
                f"skill {self.id!r}: instructions body is empty -- a skill with "
                "no instructions has nothing to inject and is almost certainly a "
                "malformed SKILL.md, not an intentionally empty skill"
            )

    @property
    def name(self) -> str:
        return self.metadata.name

    @property
    def description(self) -> str:
        return self.metadata.description
