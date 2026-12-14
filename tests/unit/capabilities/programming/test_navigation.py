import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.navigation import (NavigationIntent, answer_navigation_query,
                                            classify)
from programming.repository_model import RepositoryUnderstandingEngine


def _write(tmp, rel, content):
    full = os.path.join(tmp, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as f:
        f.write(content)


# classify

def test_classify_who_owns():
    intent, symbol = classify("Which module owns Authenticator?")
    assert intent == NavigationIntent.WHO_OWNS
    assert symbol == "Authenticator"


def test_classify_owner_of_phrasing():
    intent, symbol = classify("owner of CacheManager")
    assert intent == NavigationIntent.WHO_OWNS
    assert symbol == "CacheManager"


def test_classify_who_implements():
    intent, symbol = classify("Who implements Repository?")
    assert intent == NavigationIntent.WHO_IMPLEMENTS
    assert symbol == "Repository"


def test_classify_find_every():
    intent, symbol = classify("Find every cache.")
    assert intent == NavigationIntent.FIND_EVERY
    assert symbol == "cache"


def test_classify_where_does_begin():
    intent, symbol = classify("Where does authentication begin?")
    assert intent == NavigationIntent.WHERE_DOES
    assert symbol == "authentication"


def test_classify_trace_request_flow():
    intent, symbol = classify("Trace request flow.")
    assert intent == NavigationIntent.TRACE
    assert symbol == "request"


def test_classify_unknown_for_unrelated_text():
    intent, symbol = classify("Please write a poem about the ocean")
    assert intent == NavigationIntent.UNKNOWN


# answer_navigation

def test_answer_who_owns_resolves_against_real_repo():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "auth.py", "class Authenticator:\n    pass\n")
        result = answer_navigation_query(engine, tmp, "Which module owns Authenticator?")
        assert result.intent == NavigationIntent.WHO_OWNS
        assert result.found is True
        assert result.answer == "auth.py"


def test_answer_where_does_begin_uses_owner_and_trace():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "auth.py",
               "def authentication():\n    return verify()\n\n"
               "def verify():\n    return True\n")
        result = answer_navigation_query(engine, tmp, "Where does authentication begin?")
        assert result.found is True
        assert result.details["owner"] == "auth.py"
        assert "auth.verify" in result.details["call_chain"]


def test_answer_trace_request_flow():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "req.py",
               "def request():\n    return handle()\n\n"
               "def handle():\n    return finish()\n\n"
               "def finish():\n    return 1\n")
        result = answer_navigation_query(engine, tmp, "Trace request flow.")
        assert result.found is True
        assert "req.handle" in result.details["call_chain"]
        assert "req.finish" in result.details["call_chain"]


def test_answer_find_every_cache():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "x.py", "class RedisCache:\n    pass\n")
        _write(tmp, "y.py", "def cache_lookup():\n    pass\n")
        result = answer_navigation_query(engine, tmp, "Find every cache.")
        assert result.found is True
        names = {name for _, name in result.answer}
        assert "RedisCache" in names
        assert "cache_lookup" in names


def test_answer_who_implements():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "iface.py", "class Repository:\n    pass\n\nclass SqlRepository(Repository):\n    pass\n")
        result = answer_navigation_query(engine, tmp, "Who implements Repository?")
        assert result.found is True
        assert "iface.SqlRepository" in result.answer


def test_answer_unknown_query_is_safe_not_found():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "z.py", "def f():\n    pass\n")
        result = answer_navigation_query(engine, tmp, "Please write a poem about the ocean")
        assert result.found is False
        assert result.intent == NavigationIntent.UNKNOWN


def test_answer_missing_symbol_is_safe_not_found():
    engine = RepositoryUnderstandingEngine()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "z.py", "def f():\n    pass\n")
        result = answer_navigation_query(engine, tmp, "Which module owns DoesNotExist?")
        assert result.found is False
        assert result.answer is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
