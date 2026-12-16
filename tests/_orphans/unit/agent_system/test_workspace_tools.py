"""Tests for workspace_tools -- Phase 2's search_code/find_files/diff/file_info."""
from __future__ import annotations

import pytest

from agent_system.registry import ToolRegistry
from agent_system.workspace_policy import WorkspacePolicy, WorkspacePolicyError
from agent_system.workspace_tools import register_workspace_tools


@pytest.fixture
def workspace(tmp_path):
    """A small tree: two python files with known content, a nested
    subdirectory, a noise directory that should be excluded by default,
    and a binary file."""
    root = tmp_path / "project"
    root.mkdir()

    (root / "main.py").write_text("def main():\n    print('hello world')\n    # TODO: add args\n")
    (root / "utils.py").write_text("def helper():\n    return 42\n\ndef other():\n    pass\n")

    sub = root / "sub"
    sub.mkdir()
    (sub / "nested.py").write_text("class Nested:\n    def method(self):\n        pass\n")

    noise = root / "node_modules"
    noise.mkdir()
    (noise / "ignored.py").write_text("def should_not_be_found(): pass\n")

    (root / "image.bin").write_bytes(b"\x00\x01\x02binarydata\xff\xfe")

    policy = WorkspacePolicy(allowed_roots=[root], _include_default_blocklist=False)
    return policy, root


@pytest.fixture
def registry_workspace(workspace):
    policy, root = workspace
    registry = ToolRegistry()
    register_workspace_tools(registry, policy)
    return registry, policy, root


class TestSearchCode:
    @pytest.mark.asyncio
    async def test_finds_literal_match(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        result = await registry.invoke("workspace.search_code", query="def helper")
        assert "utils.py" in result

    @pytest.mark.asyncio
    async def test_case_insensitive_by_default(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        result = await registry.invoke("workspace.search_code", query="HELLO WORLD")
        assert "main.py" in result

    @pytest.mark.asyncio
    async def test_case_sensitive_excludes_wrong_case(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        result = await registry.invoke("workspace.search_code", query="HELLO WORLD", case_sensitive=True)
        assert "No matches" in result

    @pytest.mark.asyncio
    async def test_regex_mode(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        result = await registry.invoke("workspace.search_code", query=r"def \w+\(self\)", regex=True)
        assert "nested.py" in result

    @pytest.mark.asyncio
    async def test_invalid_regex_raises_value_error(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        with pytest.raises(ValueError):
            await registry.invoke("workspace.search_code", query="(unclosed", regex=True)

    @pytest.mark.asyncio
    async def test_excludes_noise_directories_by_default(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        result = await registry.invoke("workspace.search_code", query="should_not_be_found")
        assert "No matches" in result

    @pytest.mark.asyncio
    async def test_skips_binary_files(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        result = await registry.invoke("workspace.search_code", query="binarydata")
        assert "No matches" in result

    @pytest.mark.asyncio
    async def test_file_pattern_filters_search(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        result = await registry.invoke("workspace.search_code", query="def", file_pattern="utils.py")
        assert "utils.py" in result
        assert "main.py" not in result

    @pytest.mark.asyncio
    async def test_rejects_path_outside_policy(self, registry_workspace, tmp_path):
        registry, _policy, _root = registry_workspace
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        with pytest.raises(WorkspacePolicyError):
            await registry.invoke("workspace.search_code", query="x", path=str(outside))

    @pytest.mark.asyncio
    async def test_omitting_path_uses_allowed_roots(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        result = await registry.invoke("workspace.search_code", query="def helper")
        assert "utils.py" in result

    @pytest.mark.asyncio
    async def test_no_allowed_roots_and_no_path_raises(self):
        policy = WorkspacePolicy(_include_default_blocklist=False)  # empty allowed_roots
        registry = ToolRegistry()
        register_workspace_tools(registry, policy)
        with pytest.raises(WorkspacePolicyError):
            await registry.invoke("workspace.search_code", query="x")


class TestFindFiles:
    @pytest.mark.asyncio
    async def test_glob_pattern_matches(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        result = await registry.invoke("workspace.find_files", pattern="*.py")
        assert "main.py" in result
        assert "utils.py" in result
        assert "nested.py" in result

    @pytest.mark.asyncio
    async def test_excludes_noise_directories(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        result = await registry.invoke("workspace.find_files", pattern="*.py")
        assert "ignored.py" not in result

    @pytest.mark.asyncio
    async def test_no_matches_message(self, registry_workspace):
        registry, _policy, _root = registry_workspace
        result = await registry.invoke("workspace.find_files", pattern="*.nonexistent")
        assert "No files matching" in result

    @pytest.mark.asyncio
    async def test_path_must_be_a_directory(self, registry_workspace):
        registry, _policy, root = registry_workspace
        with pytest.raises(ValueError):
            await registry.invoke("workspace.find_files", pattern="*.py", path=str(root / "main.py"))

    @pytest.mark.asyncio
    async def test_rejects_path_outside_policy(self, registry_workspace, tmp_path):
        registry, _policy, _root = registry_workspace
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        with pytest.raises(WorkspacePolicyError):
            await registry.invoke("workspace.find_files", pattern="*.py", path=str(outside))


class TestDiff:
    @pytest.mark.asyncio
    async def test_identical_files(self, registry_workspace):
        registry, _policy, root = registry_workspace
        result = await registry.invoke(
            "workspace.diff", path_a=str(root / "main.py"), path_b=str(root / "main.py"),
        )
        assert "identical" in result

    @pytest.mark.asyncio
    async def test_different_files_produce_unified_diff(self, registry_workspace):
        registry, _policy, root = registry_workspace
        result = await registry.invoke(
            "workspace.diff", path_a=str(root / "main.py"), path_b=str(root / "utils.py"),
        )
        assert "---" in result and "+++" in result
        assert "@@" in result

    @pytest.mark.asyncio
    async def test_missing_file_returns_message_not_exception(self, registry_workspace):
        registry, _policy, root = registry_workspace
        result = await registry.invoke(
            "workspace.diff", path_a=str(root / "main.py"), path_b=str(root / "does_not_exist.py"),
        )
        assert "does not exist" in result

    @pytest.mark.asyncio
    async def test_rejects_path_outside_policy(self, registry_workspace, tmp_path):
        registry, _policy, root = registry_workspace
        outside = tmp_path / "elsewhere.py"
        outside.write_text("x")
        with pytest.raises(WorkspacePolicyError):
            await registry.invoke("workspace.diff", path_a=str(root / "main.py"), path_b=str(outside))


class TestFileInfo:
    @pytest.mark.asyncio
    async def test_file_metadata(self, registry_workspace):
        registry, _policy, root = registry_workspace
        result = await registry.invoke("workspace.file_info", path=str(root / "main.py"))
        assert "type: file" in result
        assert "size:" in result
        assert "extension: .py" in result

    @pytest.mark.asyncio
    async def test_directory_metadata(self, registry_workspace):
        registry, _policy, root = registry_workspace
        result = await registry.invoke("workspace.file_info", path=str(root))
        assert "type: directory" in result

    @pytest.mark.asyncio
    async def test_nonexistent_path_returns_message(self, registry_workspace):
        registry, _policy, root = registry_workspace
        result = await registry.invoke("workspace.file_info", path=str(root / "nope.txt"))
        assert "does not exist" in result

    @pytest.mark.asyncio
    async def test_rejects_path_outside_policy(self, registry_workspace, tmp_path):
        registry, _policy, _root = registry_workspace
        outside = tmp_path / "elsewhere.txt"
        outside.write_text("x")
        with pytest.raises(WorkspacePolicyError):
            await registry.invoke("workspace.file_info", path=str(outside))


class TestRegistration:
    def test_all_four_tools_registered_as_read_only(self, tmp_path):
        policy = WorkspacePolicy(allowed_roots=[tmp_path], _include_default_blocklist=False)
        registry = ToolRegistry()
        names = register_workspace_tools(registry, policy)
        assert set(names) == {
            "workspace.search_code", "workspace.find_files", "workspace.diff", "workspace.file_info",
        }
        for name in names:
            spec = registry.get(name)
            assert spec.risk_tier == "read_only"
            assert spec.graduated is True
