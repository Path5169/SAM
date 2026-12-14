"""Strict, provenance-preserving curated training dataset validation."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


_SECRET = re.compile(r"(?:api[_-]?key|password|secret|token)\s*[:=]\s*\S+|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----", re.I)
_UNSAFE = re.compile(r"\b(?:disable|bypass)\s+(?:security|safety|permission)|\bsteal\b|\bransomware\b", re.I)


@dataclass(frozen=True)
class DatasetExample:
    instruction: str
    answer: str
    category: str
    provenance: dict[str, Any]
    preference_rejected: str | None = None

    def fingerprint(self) -> str:
        return hashlib.sha256((self.instruction.strip().lower() + "\0" + self.answer.strip().lower()).encode()).hexdigest()


@dataclass(frozen=True)
class ValidationReport:
    accepted: tuple[DatasetExample, ...]
    rejected: tuple[str, ...]


class DatasetValidator:
    """Reject malformed, duplicate, secret-bearing, unsafe, and untraceable examples."""
    def validate(self, examples: Iterable[DatasetExample]) -> ValidationReport:
        accepted: list[DatasetExample] = []
        rejected: list[str] = []
        seen: set[str] = set()
        for number, example in enumerate(examples, 1):
            prefix = f"example {number}"
            if not all((example.instruction.strip(), example.answer.strip(), example.category.strip())):
                rejected.append(f"{prefix}: instruction, answer, and category are required")
                continue
            if not example.provenance.get("source_type") or not example.provenance.get("source_id"):
                rejected.append(f"{prefix}: traceable provenance requires source_type and source_id")
                continue
            text = "\n".join(filter(None, [example.instruction, example.answer, example.preference_rejected]))
            if _SECRET.search(text):
                rejected.append(f"{prefix}: potential credential or private key")
                continue
            if _UNSAFE.search(text):
                rejected.append(f"{prefix}: unsafe instruction")
                continue
            fingerprint = example.fingerprint()
            if fingerprint in seen:
                rejected.append(f"{prefix}: duplicate example")
                continue
            seen.add(fingerprint)
            accepted.append(example)
        return ValidationReport(tuple(accepted), tuple(rejected))

    def write_curated_jsonl(self, report: ValidationReport, destination: Path | str) -> str:
        if report.rejected:
            raise ValueError("Refusing to write a dataset containing rejected examples.")
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(asdict(example), sort_keys=True, ensure_ascii=False) for example in report.accepted]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return hashlib.sha256(path.read_bytes()).hexdigest()
