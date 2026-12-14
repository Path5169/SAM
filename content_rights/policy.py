"""Content rights policy loader and defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping


_VALID_MODES = {"enforce", "permissive"}
_VALID_VISIBILITIES = {"private", "unlisted", "public"}


@dataclass(frozen=True)
class RightsGatePolicy:
    mode: str = "enforce"
    require_ownership_assertion: bool = True
    require_human_approval_above: str = "private"

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"Invalid content rights mode: {self.mode!r}")
        if self.require_human_approval_above not in _VALID_VISIBILITIES:
            raise ValueError(
                f"Invalid approval ceiling: {self.require_human_approval_above!r}"
            )


def load_policy(env: Mapping[str, str] | None = None) -> RightsGatePolicy:
    source = os.environ if env is None else env
    raw_mode = (source.get("SAM_CONTENT_RIGHTS_MODE") or "enforce").strip().lower()
    mode = raw_mode if raw_mode in _VALID_MODES else "enforce"

    raw_owner = (source.get("SAM_CONTENT_RIGHTS_REQUIRE_OWNERSHIP") or "true").strip().lower()
    require_ownership = raw_owner not in {"0", "false", "no", "off"}

    raw_above = (source.get("SAM_CONTENT_RIGHTS_REQUIRE_APPROVAL_ABOVE") or "private").strip().lower()
    above = raw_above if raw_above in _VALID_VISIBILITIES else "private"

    return RightsGatePolicy(
        mode=mode,
        require_ownership_assertion=require_ownership,
        require_human_approval_above=above,
    )
