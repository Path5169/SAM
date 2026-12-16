from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from api_registry.adapters.weather import WeatherAdapter, describe_weather_code
from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityBadRequestError, CapabilityNotFoundError

_GEOCODE_RESPONSE = {
    "results": [{"latitude": 35.6895, "longitude": 139.6917, "name": "Tokyo", "country": "Japan"}]
}
_FORECAST_RESPONSE = {
    "current": {
        "temperature_2m": 22.5,
        "apparent_temperature": 23.0,
        "weather_code": 1,
        "wind_speed_10m": 10.2,
        "relative_humidity_2m": 60,
    },
    "daily": {
        "time": ["2026-08-15", "2026-08-16"],
        "weather_code": [1, 61],
        "temperature_2m_max": [25.0, 23.0],
        "temperature_2m_min": [18.0, 17.0],
        "precipitation_probability_max": [10, 70],
    },
}


class TestWeatherAdapter(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.adapter = WeatherAdapter(APIRegistryConfig())

    async def test_get_forecast_success(self) -> None:
        with patch(
            "api_registry.adapters.weather.fetch_json",
            new_callable=AsyncMock,
            side_effect=[_GEOCODE_RESPONSE, _FORECAST_RESPONSE],
        ):
            forecast = await self.adapter.get_forecast("Tokyo", days=2)

        self.assertEqual(forecast.location_name, "Tokyo")
        self.assertEqual(forecast.country, "Japan")
        self.assertEqual(forecast.current_temp_c, 22.5)
        self.assertEqual(forecast.current_condition, "mainly clear")
        self.assertEqual(len(forecast.daily), 2)
        self.assertEqual(forecast.daily[1].condition, "slight rain")

    async def test_empty_location_raises_bad_request_without_network_call(self) -> None:
        with patch("api_registry.adapters.weather.fetch_json", new_callable=AsyncMock) as mock_fetch:
            with self.assertRaises(CapabilityBadRequestError):
                await self.adapter.get_forecast("   ")
            mock_fetch.assert_not_called()

    async def test_place_not_found_raises_capability_not_found(self) -> None:
        with patch(
            "api_registry.adapters.weather.fetch_json",
            new_callable=AsyncMock,
            return_value={"results": []},
        ):
            with self.assertRaises(CapabilityNotFoundError):
                await self.adapter.get_forecast("Nowhereville12345")

    async def test_days_parameter_is_clamped_to_valid_range(self) -> None:
        with patch(
            "api_registry.adapters.weather.fetch_json",
            new_callable=AsyncMock,
            side_effect=[_GEOCODE_RESPONSE, _FORECAST_RESPONSE],
        ) as mock_fetch:
            await self.adapter.get_forecast("Tokyo", days=999)
        forecast_url = mock_fetch.call_args_list[1].args[0]
        self.assertIn("forecast_days=7", forecast_url)

    async def test_result_is_cached_on_second_identical_call(self) -> None:
        with patch(
            "api_registry.adapters.weather.fetch_json",
            new_callable=AsyncMock,
            side_effect=[_GEOCODE_RESPONSE, _FORECAST_RESPONSE],
        ) as mock_fetch:
            await self.adapter.get_forecast("Tokyo", days=1)
            await self.adapter.get_forecast("Tokyo", days=1)
        self.assertEqual(mock_fetch.call_count, 2)  # not 4 -- second call hit the cache


class TestDescribeWeatherCode(unittest.TestCase):
    def test_known_code(self) -> None:
        self.assertEqual(describe_weather_code(0), "clear sky")

    def test_unknown_code_does_not_raise(self) -> None:
        self.assertEqual(describe_weather_code(-1), "unknown conditions")


if __name__ == "__main__":
    unittest.main()
