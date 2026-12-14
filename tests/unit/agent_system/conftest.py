"""Shared test setup for agent_system/tests.

agent_system/hand_tools.py imports `actuation.core.action` as an
absolute import (see that module's docstring), which only resolves if
`core/` -- specifically that directory, NOT the repo root -- is on
sys.path. In the real running app this is set up by
application/composition/paths.py's component-root walk before
bootstrap_agent_system() is ever called; standalone tests need the same
thing done manually, same as other components' own test suites already do
(see e.g. core/idle_cycle/tests/conftest.py,
runtime/tests/test_cli.py).

Deliberately inserts the SPECIFIC `core/` directory, not the repo root
itself -- paths.py's own header comment warns that putting a directory
with many unrelated packages on sys.path turns every sibling
subdirectory into an importable (and potentially shadowing) namespace
package. Only the directory the `actuation` package (formerly
`components/actuation/actuation`, biological-metaphor dissolution pass)
actually lives under is added.
"""
from __future__ import annotations

import sys
from pathlib import Path

_AGENT_SYSTEM_TESTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _AGENT_SYSTEM_TESTS_DIR.parent.parent
_ACTUATION_PARENT = _PROJECT_ROOT / "core"

if _ACTUATION_PARENT.is_dir() and str(_ACTUATION_PARENT) not in sys.path:
    sys.path.insert(0, str(_ACTUATION_PARENT))
