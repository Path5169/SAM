"""tests/unit/brain/test_companion_personality.py

Behavioral tests for SAM's persistent CompanionPersonality and Identity integration.
"""
from __future__ import annotations

from brain.identity.identity import Identity
from brain.identity.personality import (
    CommunicationContext,
    CompanionPersonality,
    EpistemicState,
    PersonalityTraits,
)


def test_personality_system_prompt_varies_by_context() -> None:
    p = CompanionPersonality()
    casual = p.build_system_prompt(CommunicationContext.CASUAL)
    tech = p.build_system_prompt(CommunicationContext.TECHNICAL, active_project="NexusFlow")
    voice = p.build_system_prompt(CommunicationContext.BRIEFING, voice_mode=True)

    assert "SAM" in casual
    assert "friendly, intelligent, slightly sarcastic" in casual
    assert "NexusFlow" in tech
    assert "Challenge flawed assumptions" in tech
    assert "spoken aloud" in voice


def test_identity_as_system_context_uses_companion_personality() -> None:
    ident = Identity()
    ctx = ident.as_system_context(CommunicationContext.PROBLEM_DETECTED, active_project="SAM")
    assert "SAM" in ctx
    assert "Core values:" in ctx
    assert "Hard constraints:" in ctx
    assert "problem_detected" in ctx


def test_strip_chatbot_filler_removes_corporate_tropes() -> None:
    p = CompanionPersonality()
    raw = "Sure! The service is healthy, but the event router dropped two messages.\n\nHow can I assist you today?"
    cleaned = p.strip_chatbot_filler(raw)
    assert not cleaned.startswith("Sure!")
    assert "How can I assist you" not in cleaned
    assert "service is healthy" in cleaned


def test_boundary_validation_catches_emotional_manipulation_and_human_claims() -> None:
    p = CompanionPersonality()
    ok1, v1 = p.validate_boundaries("I've checked the logs and found a timeout in the worker.")
    assert ok1 and v1 == []

    ok2, v2 = p.validate_boundaries("I feel lonely when you don't talk to me.")
    assert not ok2 and "simulated_human_emotion" in v2

    ok3, v3 = p.validate_boundaries("If you cared, you would run that task.")
    assert not ok3 and "emotional_manipulation" in v3


def test_epistemic_framing_distinguishes_states() -> None:
    p = CompanionPersonality()
    inferred = p.format_with_epistemic_framing(
        "The worker stalled due to VRAM pressure.",
        EpistemicState.INFERRED,
        evidence="free VRAM dropped to 240 MB",
    )
    guessing = p.format_with_epistemic_framing("A stale lockfile may be present.", EpistemicState.GUESSING)
    unknown = p.format_with_epistemic_framing("Root cause of external API 502.", EpistemicState.UNKNOWN)

    assert "infer" in inferred.lower()
    assert "240 MB" in inferred
    assert "Hypothesis" in guessing
    assert "sufficient verified evidence" in unknown


def test_voice_adaptation_strips_markdown_cleanly() -> None:
    p = CompanionPersonality()
    spoken = p.adapt_for_voice("Check **build.py**: `pytest -q` passed.\n```python\nprint(1)\n```")
    assert "**" not in spoken
    assert "`" not in spoken
    assert "code block omitted for speech" in spoken
