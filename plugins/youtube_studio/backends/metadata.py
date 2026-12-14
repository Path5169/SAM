from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class VideoMetadata:
    title: str
    description: str
    tags: tuple[str, ...]
    category_id: str = "22"


class MetadataGenerator:
    def generate(self, *, topic: str, brief: str, tags: list[str] | None = None) -> VideoMetadata:
        topic = " ".join(topic.split())
        brief = " ".join(brief.split())
        title = topic[:90] if topic else brief[:90]
        if not title:
            raise ValueError("topic or brief is required")
        auto = re.findall(r"[A-Za-z0-9]{3,}", topic.lower())
        merged = []
        for tag in [*(tags or []), *auto]:
            clean = tag.strip().lstrip("#")
            if clean and clean.lower() not in {x.lower() for x in merged}:
                merged.append(clean[:30])
        description = brief[:4800]
        return VideoMetadata(title=title, description=description, tags=tuple(merged[:30]))
