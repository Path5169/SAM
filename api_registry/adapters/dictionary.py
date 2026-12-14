"""Free Dictionary API adapter."""
from __future__ import annotations

from dataclasses import dataclass
import urllib.parse

from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityBadRequestError, CapabilityNotFoundError
from api_registry.http import TTLCache, fetch_json

_MAX_DEFINITIONS_PER_MEANING = 2


@dataclass(frozen=True)
class Meaning:
    part_of_speech: str
    definitions: list[str]
    example: str | None = None


@dataclass(frozen=True)
class DictionaryEntry:
    word: str
    phonetic: str
    meanings: list[Meaning]


class DictionaryAdapter:
    """Adapter for dictionaryapi.dev."""

    def __init__(self, config: APIRegistryConfig) -> None:
        self.config = config
        self._cache = TTLCache(ttl_s=3600.0)

    async def define(self, word: str) -> DictionaryEntry:
        clean = (word or "").strip()
        if not clean or any(c.isspace() for c in clean):
            raise CapabilityBadRequestError("Please specify a single word to define.")
        cached = self._cache.get(clean.lower())
        if cached is not None:
            return cached

        url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{urllib.parse.quote(clean)}"
        try:
            data = await fetch_json(url, timeout_s=self.config.http_timeout_s)
        except CapabilityNotFoundError as exc:
            raise CapabilityNotFoundError(f"No dictionary entry found for '{clean}'.") from exc

        if not isinstance(data, list) or not data:
            raise CapabilityNotFoundError(f"No dictionary entry found for '{clean}'.")
        first = data[0]
        phonetic = str(first.get("phonetic") or "")
        if not phonetic:
            for p in first.get("phonetics") or []:
                if isinstance(p, dict) and p.get("text"):
                    phonetic = str(p["text"])
                    break

        meanings: list[Meaning] = []
        for m in first.get("meanings") or []:
            pos = str(m.get("partOfSpeech") or "")
            defs_raw = m.get("definitions") or []
            defs: list[str] = []
            example: str | None = None
            for d in defs_raw[:_MAX_DEFINITIONS_PER_MEANING]:
                if isinstance(d, dict) and d.get("definition"):
                    defs.append(str(d["definition"]))
                    if example is None and d.get("example"):
                        example = str(d["example"])
            if defs:
                meanings.append(Meaning(part_of_speech=pos, definitions=defs, example=example))

        entry = DictionaryEntry(word=str(first.get("word") or clean), phonetic=phonetic, meanings=meanings)
        self._cache.set(clean.lower(), entry)
        return entry
