import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.reasoner import CodeReasoner
from programming.types import IntentKind


def write(tmpdir, rel_path, content):
    full = os.path.join(tmpdir, rel_path)
    os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
    with open(full, "w") as f:
        f.write(content)
    return full


def test_build_project_model_parses_functions_and_classes():
    with tempfile.TemporaryDirectory() as tmp:
        write(tmp, "pkg/util.py", (
            "import os\n\n"
            "def add(a: int, b: int) -> int:\n"
            "    \"\"\"Adds two ints.\"\"\"\n"
            "    return a + b\n\n"
            "class Thing:\n"
            "    def method(self, x: str) -> str:\n"
            "        return x\n"
        ))
        reasoner = CodeReasoner()
        model = reasoner.build_project_model(tmp)

        assert "pkg/util.py" in model.files
        fm = model.files["pkg/util.py"]
        assert fm.syntax_error is None
        assert [f.name for f in fm.functions] == ["add"]
        assert fm.functions[0].args == [("a", "int"), ("b", "int")]
        assert fm.functions[0].return_type == "int"
        assert fm.classes[0].name == "Thing"
        assert fm.classes[0].methods[0].name == "method"
        assert "os" in fm.imports


def test_build_project_model_records_syntax_errors_without_crashing():
    with tempfile.TemporaryDirectory() as tmp:
        write(tmp, "broken.py", "def oops(:\n    pass\n")
        reasoner = CodeReasoner()
        model = reasoner.build_project_model(tmp)
        assert model.files["broken.py"].syntax_error is not None


def test_dependency_graph_links_local_imports():
    with tempfile.TemporaryDirectory() as tmp:
        write(tmp, "a.py", "import b\n")
        write(tmp, "b.py", "x = 1\n")
        reasoner = CodeReasoner()
        model = reasoner.build_project_model(tmp)
        assert "b" in model.dependency_graph["a"]


def test_classify_intent():
    reasoner = CodeReasoner()
    assert reasoner.classify_intent("please fix the bug in parse()") == IntentKind.FIX_BUG
    assert reasoner.classify_intent("write a function that adds two numbers") == IntentKind.ADD_FUNCTION
    assert reasoner.classify_intent("add unit tests for the parser") == IntentKind.ADD_TESTS


def test_symbol_exists():
    with tempfile.TemporaryDirectory() as tmp:
        write(tmp, "m.py", "def known(): pass\n")
        reasoner = CodeReasoner()
        model = reasoner.build_project_model(tmp)
        assert reasoner.symbol_exists(model, "known") is True
        assert reasoner.symbol_exists(model, "unknown") is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
