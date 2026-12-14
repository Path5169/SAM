#!/usr/bin/env python3
"""
SAM Real-Task Execution Benchmark

Why this file exists
---------------------
scripts/engineering_benchmark.py (the existing "Engineering Benchmark") is a
real, passing, 31/31 suite -- but it only exercises
`cognitive_router.TaskClassifier.classify()`. It measures whether a request
gets routed to the right *tier* (1-4) and whether a handful of keywords
already present in the input text also show up in an 80-character routing
reason string. At ~0.07ms per case, no planning, generation, or verification
code runs at all. That is a legitimate thing to benchmark (routing matters),
but it is not evidence that SAM can perform the engineering task itself, and
the mission spec's actual question -- "did this make SAM objectively better
at solving real software engineering problems?" -- can't be answered by it.

This benchmark closes that gap honestly. For each case it:
  1. Materialises a tiny real repo on disk (a real .py file, sometimes with
     a real bug in it).
  2. Calls `ProgrammingCortex.implement()` for real -- the exact method
     production code calls, with the exact production default `llm=None`.
  3. Records two DIFFERENT metrics that the routing benchmark conflates:

     - planning_correct : did SAM identify the right target_file, the right
       symbol name, and the right kind (modify vs. create)? This is the
       thing scripts/engineering_benchmark.py cannot see, and the thing the
       2026-07-01 planner fix (bare `name()` reference detection for
       FIX_BUG/REFACTOR) targets directly.
     - task_completed    : did a real, verified change actually land on
       disk? This depends on code *generation*, which requires a real
       backend (see programming/cortex.py
       -- `llm=None` is today's production default, falling back to
       NullTemplateBackend, which honestly raises NotImplementedError
       instead of fabricating a plausible-looking non-fix).

Splitting these apart is the point. A subsystem that plans correctly but
can't generate is a *generation* gap, not a planning gap -- and conflating
them (as a single pass/fail benchmark would) would misdirect the next
"improve the weakest subsystem" cycle.

Run:
    python scripts/real_task_benchmark.py
    python scripts/real_task_benchmark.py --output data/reports/real_task_results.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

SAM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SAM_ROOT / "capabilities"))  # programming package lives under capabilities/

import logging
logging.disable(logging.CRITICAL)

from programming.cortex import ProgrammingCortex  # noqa: E402


@dataclass
class RealTaskCase:
    id: str
    intent_label: str
    files: dict            # {filename: content} written before the request
    request: str
    expected_file: str
    expected_symbol: str
    expected_kind: str     # "modify" | "create"


@dataclass
class RealTaskResult:
    case_id:          str
    intent_label:      str
    planning_correct: bool
    backend:          str
    task_completed:   bool
    error:            str = ""
    detail:           str = ""


CASES: list[RealTaskCase] = [
    RealTaskCase(
        id="fix_bug_wrong_operator",
        intent_label="fix_bug",
        files={"calc.py": "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n    return a - b\n"},
        request="Fix the bug in add() in calc.py so it returns the correct sum instead of subtracting",
        expected_file="calc.py", expected_symbol="add", expected_kind="modify",
    ),
    RealTaskCase(
        id="fix_bug_wrong_comparison",
        intent_label="fix_bug",
        files={"checks.py": "def is_positive(n):\n    return n <= 0\n"},
        request="There's a bug in is_positive() in checks.py -- it returns True for zero and negative numbers.",
        expected_file="checks.py", expected_symbol="is_positive", expected_kind="modify",
    ),
    RealTaskCase(
        id="refactor_existing_function",
        intent_label="refactor",
        files={"user.py": "def get_full_name(first, last):\n    return first + ' ' + last\n"},
        request="Refactor get_full_name() in user.py to handle a missing last name gracefully",
        expected_file="user.py", expected_symbol="get_full_name", expected_kind="modify",
    ),
    RealTaskCase(
        id="add_new_function",
        intent_label="add_function",
        files={},
        request="Write a function called compute_average that returns the mean of a list of numbers",
        expected_file="generated_functions.py", expected_symbol="compute_average", expected_kind="create",
    ),
    RealTaskCase(
        id="add_function_with_bare_reference",
        intent_label="add_function",
        files={"parsers.py": "def parse_json(text):\n    import json\n    return json.loads(text)\n"},
        request="Add a function called parse_yaml, similar in spirit to parse_json()",
        expected_file="generated_functions.py", expected_symbol="parse_yaml", expected_kind="create",
    ),
]


def _run_case(case: RealTaskCase) -> RealTaskResult:
    tmp = tempfile.mkdtemp(prefix="sam_real_task_")
    try:
        for fname, content in case.files.items():
            (Path(tmp) / fname).write_text(content)

        pc = ProgrammingCortex(project_root=tmp, llm=None)
        try:
            result = pc.implement(case.request, apply=True)
        except Exception as exc:  # planning/generation crash is itself a real result
            return RealTaskResult(
                case_id=case.id, intent_label=case.intent_label,
                planning_correct=False, backend="crash", task_completed=False,
                error=f"{type(exc).__name__}: {exc}",
            )

        if not result.outcomes:
            return RealTaskResult(
                case_id=case.id, intent_label=case.intent_label,
                planning_correct=False, backend="none", task_completed=False,
                error="no tasks produced by planner",
            )

        outcome = result.outcomes[0]
        task = outcome.task
        planning_correct = (
            task.target_file == case.expected_file
            and task.spec.name == case.expected_symbol
            and task.kind == case.expected_kind
        )
        backend = outcome.generation.backend_name if outcome.generation else "none"
        task_completed = bool(outcome.apply and outcome.apply.applied)

        detail = f"got file={task.target_file} symbol={task.spec.name} kind={task.kind}"
        return RealTaskResult(
            case_id=case.id, intent_label=case.intent_label,
            planning_correct=planning_correct, backend=backend,
            task_completed=task_completed, detail=detail,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run(cases: list[RealTaskCase] | None = None) -> dict:
    cases = cases or CASES
    results = [_run_case(c) for c in cases]

    planning_correct_n = sum(1 for r in results if r.planning_correct)
    completed_n = sum(1 for r in results if r.task_completed)
    null_backend_n = sum(1 for r in results if r.backend == "null_template")

    return {
        "total": len(results),
        "planning_accuracy": round(planning_correct_n / len(results), 3) if results else 0.0,
        "task_completion_rate": round(completed_n / len(results), 3) if results else 0.0,
        "cases_blocked_by_null_backend": null_backend_n,
        "results": [asdict(r) for r in results],
    }


def _print_report(report: dict) -> None:
    print("\n" + "=" * 65)
    print("  SAM REAL-TASK EXECUTION BENCHMARK")
    print("  (separates planning accuracy from generation success --")
    print("   see docstring for why this differs from engineering_benchmark.py)")
    print("=" * 65)
    print(f"  Total cases            : {report['total']}")
    print(f"  Planning accuracy       : {report['planning_accuracy']:.1%}  "
          "(right file + right symbol + modify-vs-create)")
    print(f"  Task completion rate    : {report['task_completion_rate']:.1%}  "
          "(change actually verified + applied)")
    print(f"  Blocked by null backend : {report['cases_blocked_by_null_backend']}/{report['total']}  "
          "(llm=None -> NullTemplateBackend; see cortex.py)")
    print()
    for r in report["results"]:
        p = "✓" if r["planning_correct"] else "✗"
        c = "✓" if r["task_completed"] else "✗"
        print(f"    [{r['case_id']:<32}] plan={p} complete={c} backend={r['backend']}  {r['detail'] or r['error']}")
    print("=" * 65)
    if report["task_completion_rate"] < report["planning_accuracy"]:
        print("  Gap: SAM identifies the right target more often than it can")
        print("  actually produce a working fix for it. That gap is the")
        print("  generation backend (llm=None), not the planner. Wiring a")
        print("  real backend (generation.OllamaBackend, or an ILLM adapter")
        print("  over the Anthropic API) is the highest-leverage next step")
        print("  for this specific number -- not further planner tuning.")
        print("=" * 65)


def main() -> int:
    parser = argparse.ArgumentParser(description="SAM Real-Task Execution Benchmark")
    parser.add_argument("--output", default=None, help="Write JSON report to file")
    args = parser.parse_args()

    report = run()
    _print_report(report)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"  Report written to {args.output}")

    try:
        from benchmark_history import record as _record_history
        _record_history("real_task_benchmark", {
            "total": report["total"],
            "planning_accuracy": report["planning_accuracy"],
            "task_completion_rate": report["task_completion_rate"],
            "cases_blocked_by_null_backend": report["cases_blocked_by_null_backend"],
        })
    except Exception:
        pass  # history logging must never break the benchmark run itself

    return 0


if __name__ == "__main__":
    sys.exit(main())
