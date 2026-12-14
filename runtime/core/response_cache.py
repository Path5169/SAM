"""
runtime/core/response_cache.py

Phase 7: Performance upgrade.

A lightweight semantic-aware LRU response cache that sits between the
chat runtime and Brain.think().

Design:
  - Two-level lookup: exact match (O(1)) then soft-match (bag-of-words
    Jaccard similarity, no embedding model needed).
  - Entries expire after TTL_S seconds.
  - Max MAX_ENTRIES entries; oldest evicted when full.
  - Cache is scoped per session by default so different users get
    independent contexts.  Use shared=True for cross-session caching
    of factual queries (not conversational ones).
  - Thread-safe for asyncio; NOT multi-process safe.

Usage (in ChatRuntime._handle_input):
    cached = response_cache.lookup(session_id, user_text)
    if cached:
        return cached
    response = await brain.think(user_text)
    response_cache.store(session_id, user_text, response)
"""
from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import FrozenSet, Optional


@dataclass
class CacheEntry:
    key:        str
    query:      str
    response:   str
    session_id: str
    hit_count:  int   = 0
    created_at: float = field(default_factory=time.time)
    last_hit:   float = field(default_factory=time.time)
    shared:     bool  = False  # cross-session if True
    # Precomputed at store time so Level-2 soft-match doesn't re-normalize
    # (regex substitution + split) this entry's query on every lookup.
    norm_words: FrozenSet[str] = field(default_factory=frozenset)

    @property
    def age_s(self) -> float:
        return time.time() - self.created_at

    def touch(self) -> None:
        self.hit_count += 1
        self.last_hit = time.time()


class ResponseCache:
    """
    Fast two-level response cache for SAM's chat runtime.

    Level 1: exact key match on normalized query text.
    Level 2: Jaccard similarity above SIM_THRESHOLD.
              Only attempted if level 1 misses and the query is short
              enough that similarity is meaningful.
    """

    MAX_ENTRIES    = 512
    TTL_S          = 1800.0   # 30 minutes
    SIM_THRESHOLD  = 0.82     # Jaccard similarity threshold for soft match
    MAX_L2_WORDS   = 12       # only try soft-match for short queries

    # Intents that should NEVER be cached (conversational / state-dependent)
    _NOCACHE_PATTERNS = re.compile(
        r"\b(what time|what date|today|right now|current|latest|recent|"
        r"how are you|how do you feel|what did (i|we) say|remember|"
        r"status|progress|clear|reset|restart|my name|who am i)\b",
        re.IGNORECASE,
    )

    def __init__(self) -> None:
        # Ordered so we can evict oldest when full (Python 3.7+ dict is
        # ordered, but OrderedDict has move_to_end which is cleaner)
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self._hits   = 0
        self._misses = 0
        # Lazy eviction: only sweep for expired entries every N lookups
        # instead of on every single call (lookups vastly outnumber
        # stores on the chat hot path).
        self._lookups_since_sweep = 0
        self._sweep_every = 64

    # Public API

    def lookup(self, session_id: str, query: str,
               shared: bool = False) -> Optional[str]:
        """
        Return cached response text, or None on miss.
        Updates LRU order and hit counter on hit.
        """
        # Expired entries are already skipped inline by both the exact-
        # match and soft-match paths below (age_s < TTL_S), so a full
        # store scan isn't needed on every lookup: just periodically,
        # to keep memory bounded.
        self._lookups_since_sweep += 1
        if self._lookups_since_sweep >= self._sweep_every:
            self._evict_expired()
            self._lookups_since_sweep = 0

        if self._should_skip_cache(query):
            return None

        # Level 1: exact
        key = self._make_key(session_id, query, shared)
        entry = self._store.get(key)
        if entry and entry.age_s < self.TTL_S:
            entry.touch()
            self._store.move_to_end(key)
            self._hits += 1
            return entry.response

        # Level 2: soft match (only for short queries)
        words = query.lower().split()
        if len(words) <= self.MAX_L2_WORDS:
            match = self._soft_lookup(session_id, query, words, shared)
            if match:
                self._hits += 1
                return match

        self._misses += 1
        return None

    def store(self, session_id: str, query: str, response: str,
              shared: bool = False, ttl_override: float | None = None) -> None:
        """Cache a response. No-op if the query should not be cached."""
        if self._should_skip_cache(query) or not response:
            return
        if len(response) > 8000:
            return  # don't cache very long responses

        key = self._make_key(session_id, query, shared)
        entry = CacheEntry(
            key=key, query=query, response=response,
            session_id=session_id, shared=shared,
            norm_words=frozenset(self._normalize(query).split()),
        )
        if ttl_override:
            entry.created_at = time.time() - (self.TTL_S - ttl_override)

        self._store[key] = entry
        self._store.move_to_end(key)
        self._evict_overflow()

    def invalidate_session(self, session_id: str) -> int:
        """Remove all private entries for a session (e.g. on /clear)."""
        keys = [k for k, e in self._store.items()
                if e.session_id == session_id and not e.shared]
        for k in keys:
            del self._store[k]
        return len(keys)

    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "entries": len(self._store),
            "hits":    self._hits,
            "misses":  self._misses,
            "hit_rate": round(self._hits / total, 3) if total else 0.0,
            "max_entries": self.MAX_ENTRIES,
        }

    # Internals

    def _make_key(self, session_id: str, query: str, shared: bool) -> str:
        scope = "__shared__" if shared else session_id
        normalized = self._normalize(query)
        return hashlib.sha1(f"{scope}:{normalized}".encode()).hexdigest()

    @staticmethod
    def _normalize(text: str) -> str:
        """Lowercase, strip punctuation, collapse whitespace."""
        t = text.lower().strip()
        t = re.sub(r"[^\w\s]", " ", t)
        t = re.sub(r"\s+", " ", t)
        return t.strip()

    def _should_skip_cache(self, query: str) -> bool:
        return bool(self._NOCACHE_PATTERNS.search(query))

    def _soft_lookup(self, session_id: str, query: str,
                     words: list[str], shared: bool) -> Optional[str]:
        q_set = set(words)
        best_score = 0.0
        best_entry: Optional[CacheEntry] = None

        for entry in self._store.values():
            if entry.age_s >= self.TTL_S:
                continue
            if not shared and entry.session_id != session_id:
                continue
            if shared and not entry.shared:
                continue
            score = self._jaccard(q_set, entry.norm_words)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry and best_score >= self.SIM_THRESHOLD:
            best_entry.touch()
            return best_entry.response
        return None

    @staticmethod
    def _jaccard(a: set, b: set) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def _evict_expired(self) -> None:
        now = time.time()
        expired = [k for k, e in self._store.items()
                   if now - e.created_at >= self.TTL_S]
        for k in expired:
            del self._store[k]

    def _evict_overflow(self) -> None:
        while len(self._store) > self.MAX_ENTRIES:
            self._store.popitem(last=False)  # remove oldest


# Module-level singleton: shared across all chat runtime instances
_cache: Optional[ResponseCache] = None


def get_cache() -> ResponseCache:
    global _cache
    if _cache is None:
        _cache = ResponseCache()
    return _cache
