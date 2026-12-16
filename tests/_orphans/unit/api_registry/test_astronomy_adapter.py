from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from api_registry.adapters.astronomy import AstronomyAdapter
from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityBadRequestError

_APOD_RESPONSE = {
    "title": "A Colorful Nebula",
    "date": "2026-08-15",
    "explanation": "Today's picture shows a distant nebula in vivid color. " * 5,
    "url": "https://apod.nasa.gov/apod/image/nebula.jpg",
    "media_type": "image",
    "copyright": "Jane Astronomer",
}


class TestAstronomyAdapter(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.adapter = AstronomyAdapter(APIRegistryConfig())

    async def test_get_picture_success(self) -> None:
        with patch("api_registry.adapters.astronomy.fetch_json", new_callable=AsyncMock, return_value=_APOD_RESPONSE):
            picture = await self.adapter.get_picture_of_the_day()
        self.assertEqual(picture.title, "A Colorful Nebula")
        self.assertEqual(picture.media_type, "image")
        self.assertEqual(picture.copyright_holder, "Jane Astronomer")

    async def test_invalid_date_format_raises_bad_request_without_network_call(self) -> None:
        with patch("api_registry.adapters.astronomy.fetch_json", new_callable=AsyncMock) as mock_fetch:
            with self.assertRaises(CapabilityBadRequestError):
                await self.adapter.get_picture_of_the_day(date="not-a-date")
            mock_fetch.assert_not_called()

    async def test_valid_date_format_is_accepted(self) -> None:
        with patch("api_registry.adapters.astronomy.fetch_json", new_callable=AsyncMock, return_value=_APOD_RESPONSE) as mock_fetch:
            await self.adapter.get_picture_of_the_day(date="2026-07-04")
        called_url = mock_fetch.call_args.args[0]
        self.assertIn("date=2026-07-04", called_url)

    async def test_defaults_to_demo_key_when_unset(self) -> None:
        cfg = APIRegistryConfig()  # nasa_api_key defaults to "DEMO_KEY"
        adapter = AstronomyAdapter(cfg)
        with patch("api_registry.adapters.astronomy.fetch_json", new_callable=AsyncMock, return_value=_APOD_RESPONSE) as mock_fetch:
            await adapter.get_picture_of_the_day()
        called_url = mock_fetch.call_args.args[0]
        self.assertIn("api_key=DEMO_KEY", called_url)

    async def test_custom_key_is_used_when_configured(self) -> None:
        cfg = APIRegistryConfig(nasa_api_key="myrealkey")
        adapter = AstronomyAdapter(cfg)
        with patch("api_registry.adapters.astronomy.fetch_json", new_callable=AsyncMock, return_value=_APOD_RESPONSE) as mock_fetch:
            await adapter.get_picture_of_the_day()
        called_url = mock_fetch.call_args.args[0]
        self.assertIn("api_key=myrealkey", called_url)

    async def test_result_is_cached_per_date(self) -> None:
        with patch(
            "api_registry.adapters.astronomy.fetch_json", new_callable=AsyncMock, return_value=_APOD_RESPONSE
        ) as mock_fetch:
            await self.adapter.get_picture_of_the_day()
            await self.adapter.get_picture_of_the_day()
        self.assertEqual(mock_fetch.call_count, 1)


if __name__ == "__main__":
    unittest.main()
