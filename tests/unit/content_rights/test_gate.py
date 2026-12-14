from __future__ import annotations

import pytest

from content_rights.errors import ContentRightsDenied
from content_rights.gate import ContentRightsGate, default_gate
from content_rights.models import (
    PublishRightsRequest,
    RightsDecisionStatus,
    SourceMaterial,
)
from content_rights.policy import RightsGatePolicy


def _request(**overrides):
    base = dict(
        content_id="vid_123",
        content_type="video",
        platform="youtube",
        visibility="private",
        ownership_asserted=True,
        source_materials=(),
        approved_by_human=None,
    )
    base.update(overrides)
    return PublishRightsRequest(**base)


def test_deny_when_ownership_not_asserted():
    gate = ContentRightsGate(RightsGatePolicy())
    decision = gate.evaluate(_request(ownership_asserted=False))
    assert decision.status == RightsDecisionStatus.DENY
    assert any("ownership" in r for r in decision.reasons)


def test_deny_when_a_source_material_is_unlicensed():
    gate = ContentRightsGate(RightsGatePolicy())
    request = _request(
        source_materials=(
            SourceMaterial(name="stock_clip_1.mp4", owned_or_licensed=True),
            SourceMaterial(name="random_song.mp3", owned_or_licensed=False),
        )
    )
    decision = gate.evaluate(request)
    assert decision.status == RightsDecisionStatus.DENY
    assert any("random_song.mp3" in r for r in decision.reasons)


def test_deny_on_unrecognized_visibility():
    gate = ContentRightsGate(RightsGatePolicy())
    decision = gate.evaluate(_request(visibility="everyone-in-the-world"))
    assert decision.status == RightsDecisionStatus.DENY


def test_allow_private_with_no_human_approver():
    gate = ContentRightsGate(RightsGatePolicy())
    decision = gate.evaluate(_request(visibility="private", approved_by_human=None))
    assert decision.status == RightsDecisionStatus.ALLOW
    assert decision.effective_visibility == "private"


def test_public_without_human_approval_is_reviewed_and_capped():
    gate = ContentRightsGate(RightsGatePolicy())
    decision = gate.evaluate(_request(visibility="public", approved_by_human=None))
    assert decision.status == RightsDecisionStatus.REVIEW
    assert decision.effective_visibility == "private"
    assert decision.allowed is True


def test_public_with_human_approval_is_allowed_at_full_visibility():
    gate = ContentRightsGate(RightsGatePolicy())
    decision = gate.evaluate(
        _request(visibility="public", approved_by_human="jane@example.com")
    )
    assert decision.status == RightsDecisionStatus.ALLOW
    assert decision.effective_visibility == "public"


def test_permissive_mode_always_allows_and_never_downgrades():
    gate = ContentRightsGate(RightsGatePolicy(mode="permissive"))
    decision = gate.evaluate(
        _request(
            visibility="public",
            ownership_asserted=False,
            approved_by_human=None,
        )
    )
    assert decision.status == RightsDecisionStatus.ALLOW
    assert decision.effective_visibility == "public"


def test_enforce_raises_content_rights_denied_on_deny():
    gate = ContentRightsGate(RightsGatePolicy())
    with pytest.raises(ContentRightsDenied):
        gate.enforce(_request(ownership_asserted=False))


def test_enforce_returns_decision_on_allow_or_review():
    gate = ContentRightsGate(RightsGatePolicy())
    decision = gate.enforce(_request(visibility="unlisted"))
    assert decision.allowed is True


def test_default_gate_reads_explicit_env_dict():
    gate = default_gate({"SAM_CONTENT_RIGHTS_MODE": "permissive"})
    assert gate.policy.mode == "permissive"
