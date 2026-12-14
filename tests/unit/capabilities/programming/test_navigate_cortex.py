import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.cortex import ProgrammingCortex
from programming.navigation import NavigationIntent


def _write(tmp, rel, content):
    full = os.path.join(tmp, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as f:
        f.write(content)


def test_navigate_where_does_begin_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "auth.py",
               "def authentication():\n    return verify()\n\n"
               "def verify():\n    return True\n")
        cortex = ProgrammingCortex(project_root=tmp)
        result = cortex.navigate("Where does authentication begin?")
        assert result.found is True
        assert result.details["owner"] == "auth.py"


def test_navigate_who_owns_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "cache.py", "class RedisCache:\n    pass\n")
        cortex = ProgrammingCortex(project_root=tmp)
        result = cortex.navigate("Which module owns RedisCache?")
        assert result.found is True
        assert result.answer == "cache.py"


def test_navigate_records_engineering_memory_event():
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "f.py", "def f():\n    pass\n")
        cortex = ProgrammingCortex(project_root=tmp)
        cortex.navigate("Which module owns f?")
        events = cortex.engineering_memory.history(tmp, kind="decision")
        assert any("navigation query" in e.summary for e in events)


def test_navigate_explicit_project_root_overrides_default():
    with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
        _write(tmp_a, "a.py", "def only_in_a():\n    pass\n")
        _write(tmp_b, "b.py", "def only_in_b():\n    pass\n")
        cortex = ProgrammingCortex(project_root=tmp_a)
        result = cortex.navigate("Which module owns only_in_b?", project_root=tmp_b)
        assert result.found is True
        assert result.answer == "b.py"


def test_navigate_unknown_query_does_not_raise():
    with tempfile.TemporaryDirectory() as tmp:
        cortex = ProgrammingCortex(project_root=tmp)
        result = cortex.navigate("What's the weather today?")
        assert result.intent == NavigationIntent.UNKNOWN
        assert result.found is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
