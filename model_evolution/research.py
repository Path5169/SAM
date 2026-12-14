"""Evidence-bound research proposals; it cannot start training or promote models."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from .evaluation import EvaluationReport


@dataclass(frozen=True)
class ImprovementProposal:
    weakness: str
    evidence: dict
    capability: str
    dataset_requirements: tuple[str, ...]
    evaluation_criteria: tuple[str, ...]
    estimated_resources: dict

    def to_dict(self): return asdict(self)


class ImprovementResearcher:
    def propose(self, report: EvaluationReport) -> list[ImprovementProposal]:
        proposals = []
        for dimension, score in report.by_dimension.items():
            if score < 1.0:
                capability = "tool_usage" if dimension in {"tool_selection", "tool_execution"} else dimension
                proposals.append(ImprovementProposal(
                    weakness=f"{dimension} benchmark pass rate is {score:.0%}",
                    evidence={"benchmark_hash": report.benchmark_hash, "model_id": report.model_id, "dimension": dimension, "score": score},
                    capability=capability,
                    dataset_requirements=(f"verified {dimension} examples", "source provenance", "held-out regression cases"),
                    evaluation_criteria=(f"{dimension} pass rate must improve", "no baseline dimension regression"),
                    estimated_resources={"training": "QLoRA pilot", "min_free_vram_mb": 5900},
                ))
        return proposals
