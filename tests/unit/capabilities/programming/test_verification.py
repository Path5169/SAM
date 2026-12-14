import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.types import FunctionSpec
from programming.verification import Verifier


def make_spec(name="add", args=None, return_type="int", allowed_imports=None):
    return FunctionSpec(
        name=name,
        args=args if args is not None else [("a", "int"), ("b", "int")],
        return_type=return_type,
        behavior="adds two ints",
        allowed_imports=allowed_imports or [],
    )


def test_verify_passes_correct_code():
    v = Verifier()
    spec = make_spec()
    code = "def add(a: int, b: int) -> int:\n    return a + b\n"
    with tempfile.TemporaryDirectory() as tmp:
        result = v.verify_function(spec, code, "out.py", tmp)
    assert result.passed, result.issues


def test_verify_catches_syntax_error():
    v = Verifier()
    spec = make_spec()
    code = "def add(a: int, b: int) -> int:\n    return a +\n"
    with tempfile.TemporaryDirectory() as tmp:
        result = v.verify_function(spec, code, "out.py", tmp)
    assert not result.passed
    assert result.issues[0].kind == "syntax"


def test_verify_catches_signature_mismatch():
    v = Verifier()
    spec = make_spec()
    code = "def add(x, y, z):\n    return x + y + z\n"
    with tempfile.TemporaryDirectory() as tmp:
        result = v.verify_function(spec, code, "out.py", tmp)
    assert not result.passed
    assert any(i.kind == "signature" for i in result.issues)


def test_verify_catches_missing_function():
    v = Verifier()
    spec = make_spec(name="add")
    code = "def subtract(a, b):\n    return a - b\n"
    with tempfile.TemporaryDirectory() as tmp:
        result = v.verify_function(spec, code, "out.py", tmp)
    assert not result.passed
    assert "no function named" in result.issues[0].message


def test_verify_enforces_import_allowlist():
    v = Verifier()
    spec = make_spec(name="leaky", args=[], return_type="Any", allowed_imports=["hashlib"])
    code = "import os\ndef leaky():\n    return os.getcwd()\n"
    with tempfile.TemporaryDirectory() as tmp:
        result = v.verify_function(spec, code, "out.py", tmp)
    assert not result.passed
    assert any(i.kind == "import_violation" for i in result.issues)


def test_verify_catches_module_not_found_with_actionable_hint():
    v = Verifier()
    spec = make_spec(name="needs_fake_pkg", args=[], return_type="Any",
                      allowed_imports=["this_package_does_not_exist_xyz"])
    code = "import this_package_does_not_exist_xyz\ndef needs_fake_pkg():\n    return 1\n"
    with tempfile.TemporaryDirectory() as tmp:
        result = v.verify_function(spec, code, "out.py", tmp)
    assert not result.passed
    assert any("not installed" in (i.hint or "") for i in result.issues)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
