from __future__ import annotations

from skill_system.descriptor import SkillDescriptor, SkillMetadata
from skill_system.matcher import SkillMatcher


def _skill(id_, description, *, triggers=()) -> SkillDescriptor:
    return SkillDescriptor(
        id=id_,
        metadata=SkillMetadata(name=id_, description=description),
        instructions="do the thing",
        triggers=triggers,
    )


def test_relevant_skill_scores_above_irrelevant_one():
    matcher = SkillMatcher()
    pdf_skill = _skill("pdf_forms", "Fill and flatten PDF forms", triggers=("pdf", "form"))
    weather_skill = _skill("weather", "Look up the current weather forecast")

    matches = matcher.get_relevant(
        "can you help me fill out this pdf form",
        [pdf_skill, weather_skill],
        top_k=5,
        min_score=0.0,
    )

    assert matches[0].skill.id == "pdf_forms"
    assert matches[0].score > 0


def test_empty_query_returns_nothing():
    matcher = SkillMatcher()
    matches = matcher.get_relevant("", [_skill("a", "does a thing")])
    assert matches == []


def test_no_descriptors_returns_nothing():
    matcher = SkillMatcher()
    assert matcher.get_relevant("anything", []) == []


def test_min_score_filters_out_weak_matches():
    matcher = SkillMatcher()
    unrelated = _skill("unrelated", "completely different topic entirely")
    matches = matcher.get_relevant("fill out a pdf form", [unrelated], min_score=0.9)
    assert matches == []


def test_top_k_limits_results():
    matcher = SkillMatcher()
    skills = [_skill(f"s{i}", "pdf form filling helper") for i in range(10)]
    matches = matcher.get_relevant("pdf form", skills, top_k=2, min_score=0.0)
    assert len(matches) == 2
