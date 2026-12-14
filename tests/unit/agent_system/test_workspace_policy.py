"""Tests for WorkspacePolicy -- the filesystem sandbox.

These are the security-boundary tests Section 21 of
AUDIT_AND_PHASE1_PLAN.md specifically calls out (path traversal, blocked
paths, unauthorized writes, protected files), not just happy-path CRUD.
"""
from __future__ import annotations

import os
import sys

import pytest

from agent_system.workspace_policy import (
    WorkspacePolicy,
    WorkspacePolicyError,
    default_policy,
)


@pytest.fixture
def sandbox(tmp_path):
    """An allowed_root pointing at a real tmp dir, with the built-in
    sensitive-location blocklist turned OFF -- most tests here care
    about allow/deny-root logic specifically, not the default blocklist
    (that gets its own dedicated tests below, since it depends on
    Path.home()/env vars rather than tmp_path)."""
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    return WorkspacePolicy(allowed_roots=[allowed], _include_default_blocklist=False), allowed


class TestDenyByDefault:
    def test_empty_allowed_roots_denies_everything(self, tmp_path):
        policy = WorkspacePolicy(_include_default_blocklist=False)
        with pytest.raises(WorkspacePolicyError):
            policy.check(str(tmp_path / "anything.txt"))

    def test_is_allowed_returns_false_without_raising(self, tmp_path):
        policy = WorkspacePolicy(_include_default_blocklist=False)
        assert policy.is_allowed(str(tmp_path / "anything.txt")) is False


class TestAllowedRoots:
    def test_path_inside_allowed_root_is_accepted(self, sandbox):
        policy, allowed = sandbox
        target = allowed / "notes.txt"
        result = policy.check(str(target))
        assert result == target.resolve()

    def test_path_outside_allowed_root_is_rejected(self, sandbox, tmp_path):
        policy, _allowed = sandbox
        outside = tmp_path / "elsewhere" / "notes.txt"
        with pytest.raises(WorkspacePolicyError):
            policy.check(str(outside))

    def test_allowed_root_itself_is_accepted(self, sandbox):
        policy, allowed = sandbox
        result = policy.check(str(allowed))
        assert result == allowed.resolve()

    def test_nested_subdirectory_is_accepted(self, sandbox):
        policy, allowed = sandbox
        nested = allowed / "sub" / "dir" / "file.txt"
        result = policy.check(str(nested))
        assert result == nested.resolve()


class TestPathTraversal:
    def test_dotdot_traversal_out_of_allowed_root_is_rejected(self, sandbox, tmp_path):
        policy, allowed = sandbox
        # Literally starts inside the allowed root as a string, but
        # resolves outside it -- this is exactly the case a naive
        # str.startswith(allowed_root) check would get wrong.
        traversal = str(allowed) + "/../../etc/passwd"
        with pytest.raises(WorkspacePolicyError):
            policy.check(traversal)

    def test_dotdot_that_stays_inside_allowed_root_is_accepted(self, sandbox):
        policy, allowed = sandbox
        (allowed / "sub").mkdir()
        # allowed/sub/../file.txt resolves to allowed/file.txt -- still
        # inside the sandbox, so this should NOT be rejected just for
        # containing "..".
        traversal = str(allowed / "sub" / ".." / "file.txt")
        result = policy.check(traversal)
        assert result == (allowed / "file.txt").resolve()

    def test_empty_path_is_rejected(self, sandbox):
        policy, _allowed = sandbox
        with pytest.raises(WorkspacePolicyError):
            policy.check("")
        with pytest.raises(WorkspacePolicyError):
            policy.check("   ")

    def test_null_byte_is_rejected(self, sandbox, tmp_path):
        policy, allowed = sandbox
        with pytest.raises(WorkspacePolicyError):
            policy.check(str(allowed / "file.txt") + "\x00.jpg")


@pytest.mark.skipif(
    sys.platform.startswith("win") and not hasattr(os, "symlink"),
    reason="symlink creation requires elevated privileges on some Windows configs",
)
class TestSymlinkEscape:
    def test_symlink_inside_allowed_root_pointing_outside_is_rejected(self, sandbox, tmp_path):
        policy, allowed = sandbox
        outside_target = tmp_path / "secret.txt"
        outside_target.write_text("shh")
        link = allowed / "innocent_looking_link.txt"
        try:
            os.symlink(outside_target, link)
        except (OSError, NotImplementedError):
            pytest.skip("symlink creation not permitted in this environment")

        # The literal path is INSIDE the allowed root; only resolving
        # the symlink reveals it actually points outside. This is the
        # concrete reason check() uses Path.resolve() (follows symlinks)
        # rather than just os.path.normpath (which does not).
        with pytest.raises(WorkspacePolicyError):
            policy.check(str(link))


class TestBlockedRootsWinOverAllowed:
    def test_blocked_subdirectory_of_an_allowed_root_is_rejected(self, tmp_path):
        allowed = tmp_path / "home"
        blocked = allowed / ".ssh"
        allowed.mkdir()
        blocked.mkdir()
        policy = WorkspacePolicy(
            allowed_roots=[allowed],
            blocked_roots=[blocked],
            _include_default_blocklist=False,
        )
        # Sibling file in the allowed root: fine.
        assert policy.is_allowed(str(allowed / "notes.txt")) is True
        # File inside the blocked subdirectory: rejected, even though
        # it's nested inside an otherwise-allowed root.
        assert policy.is_allowed(str(blocked / "id_rsa")) is False

    def test_blocked_root_rejected_even_when_not_under_any_allowed_root(self, tmp_path):
        blocked = tmp_path / "secrets"
        blocked.mkdir()
        policy = WorkspacePolicy(blocked_roots=[blocked], _include_default_blocklist=False)
        with pytest.raises(WorkspacePolicyError):
            policy.check(str(blocked / "creds.json"))


class TestDefaultSensitiveBlocklist:
    def test_ssh_directory_is_blocked_by_default(self, tmp_path, monkeypatch):
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        ssh_dir = tmp_path / ".ssh"
        ssh_dir.mkdir()
        policy = WorkspacePolicy(allowed_roots=[tmp_path])  # default blocklist ON
        assert policy.is_allowed(str(ssh_dir / "id_rsa")) is False

    def test_default_blocklist_can_be_opted_out_of(self, tmp_path, monkeypatch):
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        ssh_dir = tmp_path / ".ssh"
        ssh_dir.mkdir()
        policy = WorkspacePolicy(allowed_roots=[tmp_path], _include_default_blocklist=False)
        assert policy.is_allowed(str(ssh_dir / "id_rsa")) is True


class TestReadOnlyRoots:
    def test_read_is_allowed_in_a_read_only_root(self, tmp_path):
        ro = tmp_path / "readonly"
        ro.mkdir()
        policy = WorkspacePolicy(
            allowed_roots=[ro], read_only_roots=[ro], _include_default_blocklist=False,
        )
        result = policy.check(str(ro / "file.txt"), write=False)
        assert result == (ro / "file.txt").resolve()

    def test_write_is_rejected_in_a_read_only_root(self, tmp_path):
        ro = tmp_path / "readonly"
        ro.mkdir()
        policy = WorkspacePolicy(
            allowed_roots=[ro], read_only_roots=[ro], _include_default_blocklist=False,
        )
        with pytest.raises(WorkspacePolicyError):
            policy.check(str(ro / "file.txt"), write=True)

    def test_write_is_allowed_outside_read_only_subtree(self, tmp_path):
        allowed = tmp_path / "workspace"
        ro = allowed / "readonly_subdir"
        allowed.mkdir()
        ro.mkdir()
        policy = WorkspacePolicy(
            allowed_roots=[allowed], read_only_roots=[ro], _include_default_blocklist=False,
        )
        # Writing elsewhere in the allowed root (not under the
        # read-only subdirectory) should still work.
        result = policy.check(str(allowed / "scratch.txt"), write=True)
        assert result == (allowed / "scratch.txt").resolve()


class TestDefaultPolicyFactory:
    def test_default_policy_allows_user_profile_workspace(self, monkeypatch, tmp_path):
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        policy = default_policy()
        assert policy.is_allowed(str(tmp_path / "Desktop" / "a.txt")) is True
        assert policy.is_allowed(str(tmp_path / "OneDrive" / "Desktop" / "a.txt")) is True
        assert policy.is_allowed(str(tmp_path / "Documents" / "a.txt")) is True
        assert policy.is_allowed(str(tmp_path / "Downloads" / "a.txt")) is True
        assert policy.is_allowed(str(tmp_path / "Pictures" / "photo.jpg")) is True
        assert policy.is_allowed(str(tmp_path / "Projects" / "app" / "main.py")) is True

    def test_default_policy_blocks_known_sensitive_locations(self, monkeypatch, tmp_path):
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        policy = default_policy()
        assert policy.is_allowed(str(tmp_path / ".ssh" / "id_rsa")) is False
        assert policy.is_allowed(str(tmp_path / ".aws" / "credentials")) is False

    def test_default_policy_can_add_secondary_root(self, monkeypatch, tmp_path):
        home = tmp_path / "Users" / "Parth"
        home.mkdir(parents=True)
        secondary = tmp_path / "Data"
        secondary.mkdir()
        monkeypatch.setattr("pathlib.Path.home", lambda: home)
        monkeypatch.setenv("SAM_ALLOWED_ROOTS", str(secondary))
        policy = default_policy()
        assert policy.is_allowed(str(secondary / "project" / "file.txt")) is True

class TestModelPathNormalization:
    def test_relative_desktop_path_resolves_from_user_home(self, monkeypatch, tmp_path):
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        policy = default_policy()
        assert policy.check("Desktop/SAM_TEST/result.txt") == (tmp_path / "Desktop" / "SAM_TEST" / "result.txt").resolve()

    @pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows model-path compatibility")
    def test_foreign_unix_home_is_remapped_to_real_windows_home(self, monkeypatch, tmp_path):
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        policy = default_policy()
        assert policy.check("/Users/sam/Desktop/SAM_TEST/result.txt") == (
            tmp_path / "Desktop" / "SAM_TEST" / "result.txt"
        ).resolve()
