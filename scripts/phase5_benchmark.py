"""Phase-5 benchmark catalog/learning diagnostics.

This utility only prints the registered benchmark definitions and persisted
learning statistics. It does not execute arbitrary commands or grant tools.
"""
from __future__ import annotations
import json
from agent_system.autonomy_phase5 import BenchmarkRegistry, SelfImprovementEngine


def main() -> None:
    engine = SelfImprovementEngine()
    print(json.dumps({
        "benchmarks": [b.__dict__ for b in BenchmarkRegistry.defaults().all()],
        "learning": engine.status(),
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
