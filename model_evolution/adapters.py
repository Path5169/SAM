"""Specialist LoRA adapter metadata and compatibility checks.

Adapters remain independent artifacts.  This module never merges, activates, or
silently combines them with another adapter.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


SPECIALIST_CAPABILITIES = frozenset({"reasoning", "coding", "planning", "tool_usage", "verification", "vision_interface"})


class AdapterCompatibilityError(ValueError):
    pass


@dataclass(frozen=True)
class AdapterManifest:
    adapter_id: str
    capability: str
    base_model: str
    base_checkpoint_hash: str
    tokenizer_id: str
    dataset_id: str
    training_config: dict
    evaluation_report: dict
    artifact_path: str
    artifact_sha256: str
    target_modules: tuple[str, ...]

    @classmethod
    def create(cls, *, adapter_id: str, capability: str, base_model: str, base_checkpoint_hash: str,
               tokenizer_id: str, dataset_id: str, training_config: dict, evaluation_report: dict,
               artifact_path: Path | str, target_modules: list[str]) -> "AdapterManifest":
        artifact = Path(artifact_path)
        if capability not in SPECIALIST_CAPABILITIES:
            raise AdapterCompatibilityError(f"Unsupported specialist capability: {capability}")
        if not artifact.is_file():
            raise AdapterCompatibilityError(f"Adapter artifact is missing: {artifact}")
        return cls(adapter_id, capability, base_model, base_checkpoint_hash, tokenizer_id, dataset_id,
                   training_config, evaluation_report, str(artifact.resolve()), _sha256(artifact), tuple(sorted(target_modules)))

    def verify(self) -> None:
        if _sha256(Path(self.artifact_path)) != self.artifact_sha256:
            raise AdapterCompatibilityError(f"Adapter checksum mismatch: {self.adapter_id}")

    def write(self, destination: Path | str) -> None:
        Path(destination).write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def read(cls, source: Path | str) -> "AdapterManifest":
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
        raw["target_modules"] = tuple(raw["target_modules"])
        return cls(**raw)


def assert_compatible(left: AdapterManifest, right: AdapterManifest) -> None:
    """Validation only; merging belongs to Phase 6 and must be explicit."""
    for field in ("base_model", "base_checkpoint_hash", "tokenizer_id", "target_modules"):
        if getattr(left, field) != getattr(right, field):
            raise AdapterCompatibilityError(f"Incompatible adapters: {field} differs")
    left.verify(); right.verify()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()
