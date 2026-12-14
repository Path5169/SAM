#!/usr/bin/env python3
"""Quickstart: compose, birth, inspect, and shut down the unified SAM
application. Run from anywhere; paths are resolved relative to this file.

    python3 scripts/run_application.py

Requires:
  - Python 3.11+ (uses `from __future__ import annotations` throughout)
  - Node.js on PATH (for the threat_monitor and reflex_engine TypeScript
    components, reached via integration/bridges/node/*.js)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "integration"))

from application.composition import compose


def main() -> None:
    print("Composing SAM application from", ROOT / "components", "...")
    application = compose.compose_application()

    print("\nCross-component links wired:")
    for w in application.cross_links.wired:
        print(f"  + {w}")
    print("Cross-component links deliberately not wired:")
    for link, reason in application.cross_links.skipped:
        print(f"  - {link}")

    print("\nBirthing application (validate + on_birth/on_init/on_activate, dependency-ordered)...")
    order = compose.birth(application)
    print(f"Startup order ({len(order)} components): {[str(o) for o in order]}")

    print("\nComponent health:")
    for component_id in sorted(application.adapters):
        h = application.adapters[component_id].health_check()
        print(f"  {component_id:24s} {h.status.value:10s} {h.detail}")

    print("\nShutting down...")
    compose.shutdown(application)
    print("Done.")


if __name__ == "__main__":
    main()
