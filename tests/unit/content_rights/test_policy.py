from __future__ import annotations

from content_rights.policy import RightsGatePolicy, load_policy


def test_defaults_are_enforce_and_ownership_required():
    policy = load_policy({})
    assert policy.mode == "enforce"
    assert policy.require_ownership_assertion is True
    assert policy.require_human_approval_above == "private"


def test_permissive_mode_recognized():
    policy = load_policy({"SAM_CONTENT_RIGHTS_MODE": "permissive"})
    assert policy.mode == "permissive"


def test_unrecognized_mode_falls_back_to_enforce():
    policy = load_policy({"SAM_CONTENT_RIGHTS_MODE": "garbage"})
    assert policy.mode == "enforce"


def test_require_ownership_can_be_disabled():
    policy = load_policy({"SAM_CONTENT_RIGHTS_REQUIRE_OWNERSHIP": "false"})
    assert policy.require_ownership_assertion is False


def test_unrecognized_approval_ceiling_falls_back_to_private():
    policy = load_policy(
        {"SAM_CONTENT_RIGHTS_REQUIRE_APPROVAL_ABOVE": "not-a-visibility"}
    )
    assert policy.require_human_approval_above == "private"


def test_approval_ceiling_can_be_raised_to_unlisted():
    policy = load_policy({"SAM_CONTENT_RIGHTS_REQUIRE_APPROVAL_ABOVE": "unlisted"})
    assert policy.require_human_approval_above == "unlisted"


def test_invalid_mode_rejected_by_dataclass_directly():
    import pytest

    with pytest.raises(ValueError):
        RightsGatePolicy(mode="not-a-mode")
