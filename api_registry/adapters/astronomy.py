"""NASA Astronomy Picture of the Day adapter."""
from __future__ import annotations

from dataclasses import dataclass
import re
import urllib.parse

from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityBadRequestError
from api_registry.http import TTLCache, fetch_json

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class AstronomyPicture:
    title: str
    date: str
    explanation: str
    media_url: str
    media_type: str
    copyright_holder: str | None = None


class AstronomyAdapter:
    """Adapter for NASA's APOD endpoint."""

    def __init__(self, config: APIRegistryConfig) -> None:
        self.config = config
        self._cache = TTLCache(ttl_s=3600.0)

    async def get_picture_of_the_day(self, date: str | None = None) -> AstronomyPicture:
        clean_date = (date or "").strip() or None
        if clean_date is not None and not _DATE_RE.match(clean_date):
            raise CapabilityBadRequestError(f"Invalid date format '{clean_date}'; expected YYYY-MM-DD.")
        cache_key = clean_date or "__today__"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        params: dict[str, str] = {"api_key": self.config.nasa_api_key or "DEMO_KEY"}
        if clean_date:
            params["date"] = clean_date
        url = "https://api.nasa.gov/planetary/apod?" + urllib.parse.urlencode(params)
        data = await fetch_json(url, timeout_s=self.config.http_timeout_s)
        pic = AstronomyPicture(
            title=str(data.get("title") or "Astronomy Picture of the Day"),
            date=str(data.get("date") or clean_date or ""),
            explanation=str(data.get("explanation") or ""),
            media_url=str(data.get("url") or ""),
            media_type=str(data.get("media_type") or "image"),
            copyright_holder=data.get("copyright"),
        )
        self._cache.set(cache_key, pic)
        return pic
