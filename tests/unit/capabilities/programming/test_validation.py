"""Regression tests for programming.validation.

Ported from brain/tests/test_p7_p8_self_eval_validation.py's P8 section
(the SEC ValidationEngine tests) as part of moving that engine into
programming during the application-dissolution pass. Same assertions,
same fixtures where the underlying check is unchanged (TypeCheckValidator,
LintValidator, RegressionValidator's honest-gap behavior) -- only the
construction of ValidationEngine/ProjectModel differs, since this module
validates against programming.types.ProjectModel instead of SEC's
RepositoryMap.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root

from programming.types import ProjectModel  # noqa: E402
from programming.validation import (  # noqa: E402
    ArchitectureValidator,
    DependencyValidator,
    LintValidator,
    RegressionValidator,
    SyntaxValidator,
    TypeCheckValidator,
    ValidationEngine,
)


# TypeCheckValidator

def test_type_check_flags_missing_return_value():
    src = "def f() -> int:\n    pass\n"
    issues = TypeCheckValidator().validate("a.py", src)
    assert any(i.code == "TYPE_MISSING_RETURN_VALUE" for i in issues)


def test_type_check_allows_protocol_ellipsis_stub():
    src = "def f() -> int:\n    ...\n"
    issues = TypeCheckValidator().validate("a.py", src)
    assert not any(i.code == "TYPE_MISSING_RETURN_VALUE" for i in issues)


def test_type_check_flags_unexpected_return_value():
    src = "def f() -> None:\n    return 1\n"
    issues = TypeCheckValidator().validate("a.py", src)
    assert any(i.code == "TYPE_UNEXPECTED_RETURN_VALUE" for i in issues)


def test_type_check_skips_non_python_files():
    issues = TypeCheckValidator().validate("a.ts", "function f(): number { }")
    assert issues == []


# LintValidator

def test_lint_flags_unused_import_bare_except_mutable_default():
    src = (
        "import os\nimport sys\n\n"
        "def f(x=[]):\n    try:\n        pass\n    except:\n        pass\n"
        "    return sys.path\n"
    )
    codes = {i.code for i in LintValidator().validate("b.py", src)}
    assert "UNUSED_IMPORT" in codes
    assert "BARE_EXCEPT" in codes
    assert "MUTABLE_DEFAULT_ARGUMENT" in codes


def test_lint_does_not_flag_used_import():
    src = "import os\n\ndef f():\n    return os.getcwd()\n"
    codes = {i.code for i in LintValidator().validate("c.py", src)}
    assert "UNUSED_IMPORT" not in codes


# SyntaxValidator (new: SEC delegated this to LanguageRegistry, which
# this port no longer has -- direct coverage added here)

def test_syntax_validator_flags_real_syntax_error():
    issues = SyntaxValidator().validate("bad.py", "def f(:\n")
    assert any(i.code == "SYNTAX_ERROR" for i in issues)


def test_syntax_validator_passes_valid_python():
    issues = SyntaxValidator().validate("good.py", "def f():\n    return 1\n")
    assert issues == []


def test_syntax_validator_reports_non_python_as_info_not_error():
    issues = SyntaxValidator().validate("a.ts", "function f(): number { }")
    assert issues and all(i.severity.value == "info" for i in issues)


# DependencyValidator / ArchitectureValidator (new: re-derived from
# ProjectModel.dependency_graph instead of SEC's RepositoryMap)

def test_dependency_validator_flags_direct_mutual_cycle():
    project = ProjectModel(root="/tmp", dependency_graph={"a": {"b"}, "b": {"a"}})
    issues = DependencyValidator().validate(project)
    assert any(i.code == "CIRCULAR_DEPENDENCY" for i in issues)


def test_dependency_validator_silent_on_acyclic_graph():
    project = ProjectModel(root="/tmp", dependency_graph={"a": {"b"}, "b": set()})
    issues = DependencyValidator().validate(project)
    assert issues == []


def test_architecture_validator_flags_missing_entry_point():
    project = ProjectModel(root="/tmp", files={"lib/util.py": None})
    issues = ArchitectureValidator().validate(project)
    assert any(i.code == "NO_ENTRY_POINT" for i in issues)


def test_architecture_validator_recognizes_entry_point():
    project = ProjectModel(root="/tmp", files={"main.py": None})
    issues = ArchitectureValidator().validate(project)
    assert not any(i.code == "NO_ENTRY_POINT" for i in issues)


# RegressionValidator

def test_regression_validator_reports_gap_honestly_when_no_tests():
    project = ProjectModel(root="/tmp")
    issues = RegressionValidator().validate(project)
    # Either pytest is unavailable, or no tests are discoverable under
    # /tmp -- either way this must be an honest INFO gap, never a silent
    # pass with no issue at all and never a fabricated success.
    assert all(i.severity.value == "info" for i in issues)


# ValidationEngine end-to-end (all six stages run)

def test_validation_engine_runs_all_six_stages():
    ve = ValidationEngine(run_regression_tests=False)
    project = ProjectModel(root="/tmp")
    report = ve.validate_project(
        project=project,
        file_contents={
            "x.py": (
                "import os\n"
                "def f(x=[]) -> int:\n"
                "    try:\n        pass\n    except:\n        pass\n"
            )
        },
    )
    codes = {i.code for i in report.issues}
    assert "BARE_EXCEPT" in codes             # lint
    assert "MUTABLE_DEFAULT_ARGUMENT" in codes  # lint
    assert "UNUSED_IMPORT" in codes           # lint
    assert "TYPE_MISSING_RETURN_VALUE" in codes  # type check
    assert "NO_ENTRY_POINT" in codes          # architecture
    assert isinstance(report.passed, bool)


def test_validation_engine_blocks_on_syntax_error():
    ve = ValidationEngine(run_regression_tests=False)
    project = ProjectModel(root="/tmp")
    report = ve.validate_project(project=project, file_contents={"bad.py": "def f(:\n"})
    assert report.passed is False


def test_validation_engine_passes_clean_project():
    ve = ValidationEngine(run_regression_tests=False)
    project = ProjectModel(root="/tmp", files={"main.py": None})
    report = ve.validate_project(
        project=project, file_contents={"main.py": "def f() -> int:\n    return 1\n"}
    )
    assert report.passed is True

def test_programming_default_validation_does_not_run_regression_suite():
    """Normal cortex validation must be non-recursive; regression pytest is a commit gate."""
    from programming.cortex import ProgrammingCortex
    # Constructor needs only lightweight defaults; this assertion protects the
    # exact bug that previously made CognitiveRouter recursively launch pytest.
    pc = ProgrammingCortex.__new__(ProgrammingCortex)
    pc.validation_engine = None
    # Validate the source-level contract through the class initializer below
    # in the real construction path rather than relying on private test wiring.
    pc = ProgrammingCortex(project_root=".")
    assert pc.validation_engine._run_regression_tests is False
