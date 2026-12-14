"""
skill_system/manager.py

SkillManager: loads/holds SkillDescriptors, owns enable/disable state
(mirroring plugin_system.manager.PluginManager's split between a static
Descriptor and manager-owned runtime state), and answers the one
question SAM's response pipeline actually needs at inference time:
"given what the user just asked, which installed skills' instructions
are worth putting in front of the model, and as what text?"

Boundary this enforces, on purpose, same spirit as PluginManager's
"never constructs a component": SkillManager never touches
agent_system.ToolRegistry and never executes anything. It hands back
plain strings. Wiring those strings into the actual prompt sent to the
model is the caller's job -- see docs/skills/SKILLS.md "Wiring it in"
section for where that call belongs in brain's own pipeline
(brain/executive/response_builder.py's `context` dict is the intended
seam: ResponseBuilder.build(..., context={...}) already accepts an
open dict, so a manager.get_context_for_query() result can be merged in
there without response_builder.py needing to know skill_system exists).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from .descriptor import SkillDescriptor
from .discovery import discover_skills
from .errors import SkillNotFoundError
from .installer import install_skill_from_zip, uninstall_skill
from .matcher import SkillMatch, SkillMatcher

_log = logging.getLogger("sam.skill_system.manager")

DEFAULT_TOP_K = 3
DEFAULT_MIN_SCORE = 0.15


@dataclass
class SkillRecord:
    descriptor: SkillDescriptor
    enabled: bool = True
    loaded_at: float = field(default_factory=time.time)


class SkillManager:
    def __init__(self, *, skills_dir: Path | str, matcher: Optional[SkillMatcher] = None) -> None:
        self._skills_dir = Path(skills_dir)
        self._matcher = matcher or SkillMatcher()
        self._records: dict[str, SkillRecord] = {}

    # -- lifecycle ----------------------------------------------------------

    def refresh(self) -> list[str]:
        """Re-scans skills_dir and reloads every descriptor. Enabled state
        for skills that still exist is preserved; newly-discovered skills
        default to enabled=True (matching "installing a skill should make
        it usable immediately," the same default plugin installs do NOT
        get -- plugins default disabled because they grant tool access;
        skills are inert text, so there's no equivalent reason to gate
        them behind an explicit enable step).

        Returns the list of skill ids now loaded.
        """
        discovered = discover_skills(self._skills_dir)
        previous_enabled = {sid: rec.enabled for sid, rec in self._records.items()}
        self._records = {
            d.id: SkillRecord(descriptor=d, enabled=previous_enabled.get(d.id, True))
            for d in discovered
        }
        _log.info("skill_system: loaded %d skill(s) from %s", len(self._records), self._skills_dir)
        return list(self._records.keys())

    def install_from_zip(self, zip_path: Path | str, *, skill_id: Optional[str] = None, overwrite: bool = False) -> SkillDescriptor:
        """Installs a skill from an uploaded zip and immediately loads it
        (enabled by default). This is the method a Control Deck "upload a
        skill" button, a CLI command, or an HTTP upload handler should
        call -- it does the install AND the refresh in one step so the
        skill is usable in the very next turn."""
        descriptor = install_skill_from_zip(zip_path, self._skills_dir, skill_id=skill_id, overwrite=overwrite)
        self._records[descriptor.id] = SkillRecord(descriptor=descriptor, enabled=True)
        return descriptor

    def uninstall(self, skill_id: str) -> bool:
        removed = uninstall_skill(skill_id, self._skills_dir)
        self._records.pop(skill_id, None)
        return removed

    # -- enable/disable -------------------------------------------------------

    def enable(self, skill_id: str) -> None:
        self._record(skill_id).enabled = True

    def disable(self, skill_id: str) -> None:
        self._record(skill_id).enabled = False

    def _record(self, skill_id: str) -> SkillRecord:
        record = self._records.get(skill_id)
        if record is None:
            raise SkillNotFoundError(f"no skill with id {skill_id!r} is loaded")
        return record

    # -- queries -------------------------------------------------------------

    def list_skills(self, *, enabled_only: bool = False) -> list[SkillRecord]:
        records = list(self._records.values())
        if enabled_only:
            records = [r for r in records if r.enabled]
        return sorted(records, key=lambda r: r.descriptor.id)

    def get_relevant_skills(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> list[SkillMatch]:
        enabled_descriptors = [r.descriptor for r in self._records.values() if r.enabled]
        return self._matcher.get_relevant(query, enabled_descriptors, top_k=top_k, min_score=min_score)

    def get_context_for_query(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> Optional[str]:
        """The one call most callers want: matches the query against
        enabled skills and renders the winners as a single string ready to
        merge into a prompt/context dict. Returns None (not "") when
        nothing matched, so a caller can do
        `if skill_context: context["skills"] = skill_context`
        without an extra emptiness check.
        """
        matches = self.get_relevant_skills(query, top_k=top_k, min_score=min_score)
        if not matches:
            return None
        return render_skill_context(matches)


def render_skill_context(matches: Iterable[SkillMatch]) -> str:
    """Renders matched skills as instructions text, one clearly-delimited
    block per skill so the model can tell where one skill's guidance ends
    and the next begins (and so it reads as "reference material," not as
    part of the user's message)."""
    blocks = []
    for m in matches:
        d = m.skill
        header = f"### Skill: {d.name}"
        if d.allowed_tools:
            header += f"\n(relevant tools: {', '.join(d.allowed_tools)})"
        blocks.append(f"{header}\n\n{d.instructions}")
    joined = "\n\n---\n\n".join(blocks)
    return f"The following skill instructions are relevant to this request:\n\n{joined}"
