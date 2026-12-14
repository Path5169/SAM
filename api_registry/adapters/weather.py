"""Open-Meteo weather forecast adapter."""
from __future__ import annotations

from dataclasses import dataclass
import urllib.parse

from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityBadRequestError, CapabilityNotFoundError
from api_registry.http import TTLCache, fetch_json

_WMO_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def describe_weather_code(code: int | None) -> str:
    """Translate a WMO weather code into a short human description."""
    if code is None:
        return "unknown conditions"
    return _WMO_CODES.get(int(code), "unknown conditions")


@dataclass(frozen=True)
class DailyForecast:
    date: str
    condition: str
    temp_max_c: float
    temp_min_c: float
    precipitation_chance_pct: float | None = None


@dataclass(frozen=True)
class WeatherForecast:
    location_name: str
    country: str
    current_condition: str
    current_temp_c: float
    current_feels_like_c: float
    current_humidity_pct: float
    current_wind_kmh: float
    daily: list[DailyForecast]


class WeatherAdapter:
    """Weather adapter using Open-Meteo geocoding + forecast APIs."""

    def __init__(self, config: APIRegistryConfig) -> None:
        self.config = config
        self._cache = TTLCache(ttl_s=getattr(config, "weather_cache_ttl_s", 600.0))

    async def get_forecast(self, location: str, days: int = 3) -> WeatherForecast:
        query = (location or "").strip()
        if not query:
            raise CapabilityBadRequestError("Please specify a location for the weather forecast.")
        days = max(1, min(int(days), 7))
        cache_key = f"{query.lower()}:{days}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?"
            + urllib.parse.urlencode({"name": query, "count": 1, "language": "en", "format": "json"})
        )
        geo = await fetch_json(geo_url, timeout_s=self.config.http_timeout_s)
        results = geo.get("results") or []
        if not results:
            raise CapabilityNotFoundError(f"Could not find location: {query}")
        top = results[0]
        lat, lon = top["latitude"], top["longitude"]
        name = str(top.get("name") or query)
        country = str(top.get("country") or "")

        fc_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode({
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,relative_humidity_2m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": days,
                "timezone": "auto",
            })
        )
        fc = await fetch_json(fc_url, timeout_s=self.config.http_timeout_s)
        cur = fc.get("current") or {}
        daily_raw = fc.get("daily") or {}
        times = daily_raw.get("time") or []
        codes = daily_raw.get("weather_code") or []
        tmax = daily_raw.get("temperature_2m_max") or []
        tmin = daily_raw.get("temperature_2m_min") or []
        precip = daily_raw.get("precipitation_probability_max") or []

        daily_list: list[DailyForecast] = []
        for idx, dt in enumerate(times):
            p_val = float(precip[idx]) if idx < len(precip) and precip[idx] is not None else None
            daily_list.append(
                DailyForecast(
                    date=str(dt),
                    condition=describe_weather_code(codes[idx] if idx < len(codes) else None),
                    temp_max_c=float(tmax[idx]) if idx < len(tmax) else 0.0,
                    temp_min_c=float(tmin[idx]) if idx < len(tmin) else 0.0,
                    precipitation_chance_pct=p_val,
                )
            )

        forecast = WeatherForecast(
            location_name=name,
            country=country,
            current_condition=describe_weather_code(cur.get("weather_code")),
            current_temp_c=float(cur.get("temperature_2m") or 0.0),
            current_feels_like_c=float(cur.get("apparent_temperature") or cur.get("temperature_2m") or 0.0),
            current_humidity_pct=float(cur.get("relative_humidity_2m") or 0.0),
            current_wind_kmh=float(cur.get("wind_speed_10m") or 0.0),
            daily=daily_list,
        )
        self._cache.set(cache_key, forecast)
        return forecast
