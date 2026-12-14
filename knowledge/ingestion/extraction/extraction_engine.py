"""Heuristic, syntactic extraction of nutrient units from cleaned segments.

Every extractor here matches surface patterns only; none of them judge
whether the matched content is true, important, or meaningful. New
extractors are added to PER_SEGMENT_EXTRACTORS without touching the engine
itself.
"""
import re
from collections import Counter
from typing import Callable
from ..parsing.parsing_engine import Segment
from ..cleaning.cleaning_layer import CleanedDocument
from .nutrient_models import NutrientType, NutrientUnit

_DEFINITION_PATTERN = re.compile(
    r"^(?P<term>[A-Z][\w\s\-]{1,40}?)\s+(?:is|are|refers to|means)\s+(?P<desc>.{5,})$"
)
_PROCEDURE_LINE_PATTERN = re.compile(r"^\s*(?:\d+[.)]|step\s+\d+[:.]?)\s+", re.IGNORECASE)
_RELATIONSHIP_PATTERN = re.compile(
    r"^(?P<subject>[\w\s\-]{1,40}?)\s+"
    r"(?P<relation>is part of|belongs to|depends on|causes|contains|inherits from)\s+"
    r"(?P<object>[\w\s\-]{1,60})$",
    re.IGNORECASE,
)
_REFERENCE_PATTERN = re.compile(r"(https?://\S+|\[\d+\]|\([A-Z][\w\s]+,\s*\d{4}\))")
_EXAMPLE_MARKER_PATTERN = re.compile(r"(?:e\.g\.,?|for example,?|for instance,?|such as)\s*(?P<rest>.+)", re.IGNORECASE)


def extract_definitions(segment: Segment) -> list[NutrientUnit]:
    units = []
    for line in segment.content.splitlines() or [segment.content]:
        match = _DEFINITION_PATTERN.match(line.strip())
        if match:
            units.append(NutrientUnit(
                NutrientType.DEFINITION, line.strip(), segment.segment_id, 0.7,
                {"term": match.group("term").strip()},
            ))
    return units


def extract_procedures(segment: Segment) -> list[NutrientUnit]:
    lines = segment.content.splitlines()
    matching = [line for line in lines if _PROCEDURE_LINE_PATTERN.match(line)]
    if len(matching) < 2:
        return []
    return [NutrientUnit(
        NutrientType.PROCEDURE, segment.content, segment.segment_id, 0.65,
        {"step_count": len(matching)},
    )]


def extract_relationships(segment: Segment) -> list[NutrientUnit]:
    units = []
    for line in segment.content.splitlines() or [segment.content]:
        candidate = line.strip().rstrip(".!")
        match = _RELATIONSHIP_PATTERN.match(candidate)
        if match:
            units.append(NutrientUnit(
                NutrientType.RELATIONSHIP, line.strip(), segment.segment_id, 0.6,
                {
                    "subject": match.group("subject").strip(),
                    "relation": match.group("relation").strip(),
                    "object": match.group("object").strip(),
                },
            ))
    return units


def extract_references(segment: Segment) -> list[NutrientUnit]:
    return [
        NutrientUnit(NutrientType.REFERENCE, match, segment.segment_id, 0.8, {})
        for match in _REFERENCE_PATTERN.findall(segment.content)
    ]


def extract_examples(segment: Segment) -> list[NutrientUnit]:
    match = _EXAMPLE_MARKER_PATTERN.search(segment.content)
    if not match:
        return []
    return [NutrientUnit(NutrientType.EXAMPLE, match.group("rest").strip(), segment.segment_id, 0.55, {})]


def extract_structure(segment: Segment) -> list[NutrientUnit]:
    if "header_level" not in segment.metadata:
        return []
    return [NutrientUnit(
        NutrientType.STRUCTURE, segment.metadata.get("header_title", ""), segment.segment_id, 0.9,
        {"header_level": segment.metadata["header_level"]},
    )]


def extract_facts(segment: Segment) -> list[NutrientUnit]:
    text = segment.content.strip()
    if not text or text.endswith("?") or len(text) > 400:
        return []
    return [NutrientUnit(NutrientType.FACT, text, segment.segment_id, 0.4, {})]


def extract_patterns(segments: list[Segment]) -> list[NutrientUnit]:
    """Document-wide pass: lines repeated verbatim across multiple segments
    are surfaced as a structural pattern, not evaluated for significance."""
    line_counter: Counter = Counter()
    first_segment_for_line: dict[str, str] = {}
    for segment in segments:
        for line in segment.content.splitlines() or [segment.content]:
            line = line.strip()
            if len(line) < 8:
                continue
            line_counter[line] += 1
            first_segment_for_line.setdefault(line, segment.segment_id)

    return [
        NutrientUnit(NutrientType.PATTERN, line, first_segment_for_line[line], 0.5, {"occurrences": count})
        for line, count in line_counter.items() if count >= 2
    ]


PER_SEGMENT_EXTRACTORS: dict[str, Callable[[Segment], list[NutrientUnit]]] = {
    "fact": extract_facts,
    "structure": extract_structure,
    "definition": extract_definitions,
    "reference": extract_references,
    "example": extract_examples,
    "procedure": extract_procedures,
    "relationship": extract_relationships,
}


class NutrientExtractionEngine:
    def extract(self, document: CleanedDocument, extractor_names: list[str]) -> list[NutrientUnit]:
        units: list[NutrientUnit] = []
        for segment in document.segments:
            for name in extractor_names:
                extractor = PER_SEGMENT_EXTRACTORS.get(name)
                if extractor:
                    units.extend(extractor(segment))
        if "pattern" in extractor_names:
            units.extend(extract_patterns(document.segments))
        return units
