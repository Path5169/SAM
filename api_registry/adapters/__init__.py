"""External API capability adapters for api_registry."""
from __future__ import annotations

from .astronomy import AstronomyAdapter, AstronomyPicture
from .currency import CurrencyAdapter, CurrencyConversion
from .dictionary import DictionaryAdapter, DictionaryEntry, Meaning
from .geocoding import ATTRIBUTION, GeocodingAdapter, GeocodeResult
from .news import NewsAdapter, NewsHeadline, NewsHeadlines
from .weather import DailyForecast, WeatherAdapter, WeatherForecast, describe_weather_code

__all__ = [
    "AstronomyAdapter",
    "AstronomyPicture",
    "ATTRIBUTION",
    "CurrencyAdapter",
    "CurrencyConversion",
    "DailyForecast",
    "DictionaryAdapter",
    "DictionaryEntry",
    "GeocodeResult",
    "GeocodingAdapter",
    "Meaning",
    "NewsAdapter",
    "NewsHeadline",
    "NewsHeadlines",
    "WeatherAdapter",
    "WeatherForecast",
    "describe_weather_code",
]
