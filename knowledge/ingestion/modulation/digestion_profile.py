"""Translates application-wide modulation (from the Regulation) into a
concrete digestion operating profile.

The Ingestion does not regulate the application -- it only adjusts its
own throughput and thoroughness in response to conditions the Endocrine
System already determined.
"""
from dataclasses import dataclass
from enum import Enum


class ExtractionDepth(Enum):
    SHALLOW = "shallow"
    STANDARD = "standard"
    DEEP = "deep"


_DEPTH_EXTRACTORS: dict[ExtractionDepth, list[str]] = {
    ExtractionDepth.SHALLOW: ["fact", "structure"],
    ExtractionDepth.STANDARD: ["fact", "structure", "definition", "reference", "example"],
    ExtractionDepth.DEEP: [
        "fact", "structure", "definition", "reference", "example",
        "procedure", "relationship", "pattern",
    ],
}


@dataclass(frozen=True)
class DigestionProfile:
    max_intake_per_cycle: int
    extraction_depth: ExtractionDepth
    chunk_target_chars: int

    def extractor_names(self) -> list[str]:
        return _DEPTH_EXTRACTORS[self.extraction_depth]


DEFAULT_PROFILE = DigestionProfile(
    max_intake_per_cycle=5, extraction_depth=ExtractionDepth.STANDARD, chunk_target_chars=800
)

# Modes that mean "the application needs to conserve" reduce both throughput
# and thoroughness; FOCUSED increases thoroughness; everything else uses
# the default. This table is the only place mode names are interpreted --
# resolve_profile() never imports the Regulation's Mode enum, so this
# package stays decoupled from its concrete implementation.
_LOW_INTENSITY_MODES = {"recovery", "high_load", "low_activity"}


def resolve_profile(mode: str | None, focus_modulation: float = 0.0,
                     caution_modulation: float = 0.0) -> DigestionProfile:
    if mode in _LOW_INTENSITY_MODES:
        return DigestionProfile(max_intake_per_cycle=2, extraction_depth=ExtractionDepth.SHALLOW, chunk_target_chars=600)
    if mode == "focused":
        return DigestionProfile(max_intake_per_cycle=4, extraction_depth=ExtractionDepth.DEEP, chunk_target_chars=1000)
    if focus_modulation > 0.6:
        return DigestionProfile(max_intake_per_cycle=5, extraction_depth=ExtractionDepth.DEEP, chunk_target_chars=1000)
    if caution_modulation > 0.6:
        return DigestionProfile(max_intake_per_cycle=3, extraction_depth=ExtractionDepth.STANDARD, chunk_target_chars=700)
    return DEFAULT_PROFILE
