from __future__ import annotations

import pytest

from skill_system.errors import SkillLoadError, SkillValidationError
from skill_system.parser import parse_skill_markdown

VALID = """---
name: PDF Forms
description: Fill and flatten PDF forms. Use when the user asks to fill
  out, complete, or submit a PDF form.
version: 1.2.0
triggers: [pdf, form, fill out, flatten]
allowed_tools: [terminal.run, fs.read, fs.write]
---
# PDF Forms

## When to use this skill
Use this when the user has a PDF form to fill out.
"""


def test_valid_skill_parses():
    d = parse_skill_markdown(VALID, skill_id="pdf_forms")
    assert d.id == "pdf_forms"
    assert d.name == "PDF Forms"
    assert "fill out, complete" in d.description
    assert d.metadata.version == "1.2.0"
    assert d.triggers == ("pdf", "form", "fill out", "flatten")
    assert d.allowed_tools == ("terminal.run", "fs.read", "fs.write")
    assert "When to use this skill" in d.instructions


def test_missing_frontmatter_delimiters_rejected():
    with pytest.raises(SkillLoadError):
        parse_skill_markdown("# just markdown, no frontmatter", skill_id="x")


def test_invalid_yaml_rejected():
    text = "---\nname: [unterminated\n---\nbody\n"
    with pytest.raises(SkillLoadError):
        parse_skill_markdown(text, skill_id="x")


def test_frontmatter_not_a_mapping_rejected():
    text = "---\n- just\n- a\n- list\n---\nbody\n"
    with pytest.raises(SkillLoadError):
        parse_skill_markdown(text, skill_id="x")


def test_missing_description_rejected():
    text = "---\nname: X\n---\nbody\n"
    with pytest.raises(SkillLoadError):
        parse_skill_markdown(text, skill_id="x")


def test_empty_body_rejected():
    text = "---\nname: X\ndescription: does a thing\n---\n   \n"
    with pytest.raises(SkillValidationError):
        parse_skill_markdown(text, skill_id="x")


def test_bad_skill_id_rejected():
    text = "---\ndescription: does a thing\n---\nbody\n"
    with pytest.raises(SkillValidationError):
        parse_skill_markdown(text, skill_id="Not-Valid")


def test_name_defaults_to_skill_id_when_omitted():
    text = "---\ndescription: does a thing\n---\nbody\n"
    d = parse_skill_markdown(text, skill_id="my_skill")
    assert d.name == "my_skill"


def test_comma_separated_triggers_shorthand():
    text = "---\ndescription: d\ntriggers: pdf, form,  fill out \n---\nbody\n"
    d = parse_skill_markdown(text, skill_id="x")
    assert d.triggers == ("pdf", "form", "fill out")


def test_triggers_wrong_type_rejected():
    text = "---\ndescription: d\ntriggers: 5\n---\nbody\n"
    with pytest.raises(SkillLoadError):
        parse_skill_markdown(text, skill_id="x")


def test_description_length_capped():
    text = "---\ndescription: " + ("x" * 2000) + "\n---\nbody\n"
    with pytest.raises(SkillValidationError):
        parse_skill_markdown(text, skill_id="x")
