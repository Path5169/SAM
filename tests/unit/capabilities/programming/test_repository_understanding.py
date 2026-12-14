import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (programming/ moved out of components/, biological-metaphor dissolution pass)

from programming.reasoner import CodeReasoner


def _write(tmp, rel, content):
    full = os.path.join(tmp, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as f:
        f.write(content)


def test_call_graph_resolves_function_and_method_calls():
    reasoner = CodeReasoner()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "a.py", "def helper():\n    return 1\n\ndef main():\n    return helper()\n")
        model = reasoner.build_project_model(tmp)
        assert "a.main" in model.call_graph
        assert "a.helper" in model.call_graph["a.main"]


def test_call_graph_resolves_method_calls_through_self():
    reasoner = CodeReasoner()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "b.py",
               "class Service:\n"
               "    def start(self):\n"
               "        return self.run()\n"
               "    def run(self):\n"
               "        return 1\n")
        model = reasoner.build_project_model(tmp)
        assert "b.Service.run" in model.call_graph["b.Service.start"]


def test_unresolved_calls_are_dropped_not_guessed():
    reasoner = CodeReasoner()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "c.py", "import os\n\ndef main():\n    return os.path.join('a', 'b')\n")
        model = reasoner.build_project_model(tmp)
        for callees in model.call_graph.values():
            assert "os.path.join" not in callees


def test_inheritance_graph_and_its_inverse():
    reasoner = CodeReasoner()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "d.py",
               "class Base:\n    pass\n\n"
               "class Child(Base):\n    pass\n\n"
               "class GrandChild(Child):\n    pass\n")
        model = reasoner.build_project_model(tmp)
        assert "d.Base" in model.inheritance_graph["d.Child"]
        assert "d.Child" in model.inheritance_graph["d.GrandChild"]
        assert "d.Child" in model.interface_implementations["d.Base"]
        assert model.who_implements("Base") == {"d.Child"}


def test_api_boundaries_excludes_private_names():
    reasoner = CodeReasoner()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "e.py", "def public_fn():\n    pass\n\ndef _private_fn():\n    pass\n\nclass _Hidden:\n    pass\n")
        model = reasoner.build_project_model(tmp)
        assert model.api_boundaries["e.py"] == ["public_fn"]


def test_architectural_layers_inferred_from_path():
    reasoner = CodeReasoner()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "components/programming/foo.py", "def f():\n    pass\n")
        _write(tmp, "runtime/chat/bar.py", "def g():\n    pass\n")
        _write(tmp, "top.py", "def h():\n    pass\n")
        model = reasoner.build_project_model(tmp)
        assert model.architectural_layers["components/programming/foo.py"] == "component:programming"
        assert model.architectural_layers["runtime/chat/bar.py"] == "runtime:chat"
        assert model.architectural_layers["top.py"] == "root"


def test_ownership_graph_maps_symbol_to_file():
    reasoner = CodeReasoner()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "owner.py", "class Thing:\n    pass\n\ndef make_thing():\n    pass\n")
        model = reasoner.build_project_model(tmp)
        assert model.owner_of("Thing") == "owner.py"
        assert model.owner_of("make_thing") == "owner.py"
        assert model.owner_of("does_not_exist") is None


def test_trace_calls_follows_chain():
    reasoner = CodeReasoner()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "chain.py",
               "def step1():\n    return step2()\n\n"
               "def step2():\n    return step3()\n\n"
               "def step3():\n    return 1\n")
        model = reasoner.build_project_model(tmp)
        trace = model.trace_calls("chain.step1")
        assert trace == ["chain.step2", "chain.step3"]


def test_function_index_gives_o1_lookup_same_result_as_linear_scan():
    reasoner = CodeReasoner()
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "idx.py", "def find_me():\n    pass\n")
        model = reasoner.build_project_model(tmp)
        assert model._function_index["find_me"][0][0] == "idx.py"
        assert model.find_function("find_me") == ("idx.py", model._function_index["find_me"][0][1])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
