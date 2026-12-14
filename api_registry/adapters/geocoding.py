"""OpenStreetMap Nominatim geocoding adapter."""
from __future__ import annotations

from dataclasses import dataclass
import urllib.parse

from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityBadRequestError, CapabilityNotFoundError
from api_registry.http import MinIntervalLimiter, TTLCache, fetch_json

ATTRIBUTION = "Data © OpenStreetMap contributors"


@dataclass(frozen=True)
class GeocodeResult:
    display_name: str
    latitude: float
    longitude: float
    place_type: str | None = None


class GeocodingAdapter:
    """Adapter for Nominatim forward and reverse geocoding."""

    def __init__(self, config: APIRegistryConfig) -> None:
        self.config = config
        self._cache = TTLCache(ttl_s=3600.0)
        self._limiter = MinIntervalLimiter(min_interval_s=1.0)

    def _headers(self) -> dict[str, str]:
        return {"User-Agent": self.config.identifying_user_agent()}

    async def geocode(self, query: str) -> GeocodeResult:
        clean = (query or "").strip()
        if not clean:
            raise CapabilityBadRequestError("Please specify a place name or address to geocode.")
        cached = self._cache.get(f"fwd:{clean.lower()}")
        if cached is not None:
            return cached

        await self._limiter.wait()
        url = (
            "https://nominatim.openstreetmap.org/search?"
            + urllib.parse.urlencode({"q": clean, "format": "jsonv2", "limit": 1})
        )
        data = await fetch_json(url, headers=self._headers(), timeout_s=self.config.http_timeout_s)
        if not isinstance(data, list) or not data:
            raise CapabilityNotFoundError(f"Could not find location: {clean}")
        top = data[0]
        res = GeocodeResult(
            display_name=str(top.get("display_name") or clean),
            latitude=float(top["lat"]),
            longitude=float(top["lon"]),
            place_type=top.get("type"),
        )
        self._cache.set(f"fwd:{clean.lower()}", res)
        return res

    async def reverse_geocode(self, latitude: Any, longitude: Any) -> GeocodeResult:
        try:
            lat = float(latitude)
            lon = float(longitude)
        except (TypeError, ValueError) as exc:
            raise CapabilityBadRequestError("Coordinates must be numeric.") from exc
        if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
            raise CapabilityBadRequestError("Coordinates out of range (lat in [-90, 90], lon in [-180, 180]).")
        key = f"rev:{round(lat, 5)}:{round(lon, 5)}"
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        await self._limiter.wait()
        url = (
            "https://nominatim.openstreetmap.org/reverse?"
            + urllib.parse.urlencode({"lat": lat, "lon": lon, "format": "jsonv2"})
        )
        data = await fetch_json(url, headers=self._headers(), timeout_s=self.config.http_timeout_s)
        if not isinstance(data, dict) or not data.get("display_name"):
            raise CapabilityNotFoundError(f"No address found for ({lat}, {lon})")
        res = GeocodeResult(
            display_name=str(data["display_name"]),
            latitude=lat,
            longitude=lon,
            place_type=data.get("type"),
        )
        self._cache.set(key, res)
        return res
