"""
skill_system/matcher.py

Decides which installed skills are relevant to a given query -- the piece
that makes skill_system behave like Claude's Skills (descriptions matched
against the task to decide what's worth reading) instead of like a static
"always inject everything" context dump, which would burn context budget
and dilute relevance as the skill library grows.

Same two-tier strategy as brain's own IntentEngine (see that module's
docstring): semantic (sentence-transformers) when installed, keyword
overlap fallback otherwise. This file follows that exact precedent
instead of inventing a third embedding story, so SAM has one place that
decides "is semantic matching available," not two independently-drifting
ones. If sentence-transformers is already loaded elsewhere in the process
for IntentEngine, SentenceTransformer's own model cache means this
doesn't cost a second model load in memory.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from .descriptor import SkillDescriptor

_log = logging.getLogger("sam.skill_system.matcher")

_EMBED_MODEL = "all-MiniLM-L6-v2"
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class SkillMatch:
    skill: SkillDescriptor
    score: float  # 0..1, higher = more relevant. Not comparable across
                   # matcher backends (semantic vs keyword) -- only used
                   # to rank within a single get_relevant() call.


class SkillMatcher:
    """Stateless-per-query matcher over a fixed set of descriptors. Callers
    (SkillManager) own the descriptor list and refresh; this class only
    does the scoring, same separation discovery.py/manager.py already
    keep between "find things" and "manage state."
    """

    def __init__(self) -> None:
        self._model = None
        self._SentenceTransformer = None
        import importlib.util
        self._semantic_available = importlib.util.find_spec("sentence_transformers") is not None
        if not self._semantic_available:
            _log.info(
                "skill_system: sentence-transformers not available -- using keyword "
                "fallback for skill matching (install sentence-transformers for "
                "semantic mode)"
            )

    @property
    def semantic_mode(self) -> bool:
        return self._semantic_available

    def get_relevant(
        self,
        query: str,
        descriptors: list[SkillDescriptor],
        *,
        top_k: int = 3,
        min_score: float = 0.15,
    ) -> list[SkillMatch]:
        """Returns up to top_k skills scored above min_score, highest first.
        An empty descriptor list or an empty/whitespace query always
        returns []."""
        if not descriptors or not query or not query.strip():
            return []

        if self._semantic_available:
            scored = self._score_semantic(query, descriptors)
        else:
            scored = self._score_keyword(query, descriptors)

        relevant = [m for m in scored if m.score >= min_score]
        relevant.sort(key=lambda m: m.score, reverse=True)
        return relevant[:top_k]

    # -- semantic backend -------------------------------------------------

    def _ensure_model(self):
        if self._model is None:
            if self._SentenceTransformer is None:
                from sentence_transformers import SentenceTransformer
                self._SentenceTransformer = SentenceTransformer
            self._model = self._SentenceTransformer(_EMBED_MODEL)
        return self._model

    def _score_semantic(self, query: str, descriptors: list[SkillDescriptor]) -> list[SkillMatch]:
        import numpy as np

        model = self._ensure_model()
        corpus = [_matchable_text(d) for d in descriptors]
        embeddings = model.encode([query, *corpus], normalize_embeddings=True)
        query_vec, doc_vecs = embeddings[0], embeddings[1:]
        sims = doc_vecs @ query_vec  # cosine similarity, already normalized
        return [SkillMatch(skill=d, score=float(max(0.0, min(1.0, s)))) for d, s in zip(descriptors, sims, strict=True)]

    # -- keyword fallback ---------------------------------------------------

    def _score_keyword(self, query: str, descriptors: list[SkillDescriptor]) -> list[SkillMatch]:
        query_words = set(_WORD_RE.findall(query.lower()))
        if not query_words:
            return [SkillMatch(skill=d, score=0.0) for d in descriptors]

        matches = []
        for d in descriptors:
            doc_words = set(_WORD_RE.findall(_matchable_text(d).lower()))
            trigger_words = set(_WORD_RE.findall(" ".join(d.triggers).lower()))
            overlap = query_words & doc_words
            # Trigger-word hits count double: they're an explicit,
            # author-declared activation signal, not incidental overlap
            # with prose in the description.
            trigger_overlap = query_words & trigger_words
            raw = len(overlap) + len(trigger_overlap)
            score = min(1.0, raw / max(3, len(query_words)))
            matches.append(SkillMatch(skill=d, score=score))
        return matches


def _matchable_text(d: SkillDescriptor) -> str:
    parts = [d.name, d.description, " ".join(d.triggers)]
    return " ".join(p for p in parts if p)
