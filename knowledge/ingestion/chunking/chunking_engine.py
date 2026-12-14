"""Groups cleaned segments and their extracted nutrients into digestible,
context-preserving chunks.

Chunking never splits a segment across chunk boundaries; an oversized
segment simply becomes its own chunk.
"""
from dataclasses import dataclass, field
from ..parsing.parsing_engine import Segment
from ..extraction.nutrient_models import NutrientUnit


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    order: int
    content: str
    segment_ids: list[str]
    nutrient_units: list[NutrientUnit] = field(default_factory=list)
    char_count: int = 0


class ChunkingEngine:
    def chunk(self, intake_identifier: str, segments: list[Segment],
              nutrient_units: list[NutrientUnit], target_chars: int) -> list[Chunk]:
        chunks: list[Chunk] = []
        current_segments: list[Segment] = []
        current_chars = 0

        def flush(order: int) -> Chunk | None:
            if not current_segments:
                return None
            content = "\n\n".join(s.content for s in current_segments)
            ids = [s.segment_id for s in current_segments]
            units = [u for u in nutrient_units if u.source_segment_id in ids]
            return Chunk(
                chunk_id=f"{intake_identifier}:chunk{order}",
                order=order,
                content=content,
                segment_ids=ids,
                nutrient_units=units,
                char_count=len(content),
            )

        order = 0
        for segment in segments:
            seg_len = len(segment.content)
            if current_segments and current_chars + seg_len > target_chars:
                flushed = flush(order)
                if flushed:
                    chunks.append(flushed)
                    order += 1
                current_segments, current_chars = [], 0
            current_segments.append(segment)
            current_chars += seg_len

        flushed = flush(order)
        if flushed:
            chunks.append(flushed)
        return chunks
