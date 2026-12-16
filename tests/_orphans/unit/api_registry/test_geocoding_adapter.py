from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from api_registry.adapters.geocoding import GeocodingAdapter
from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityBadRequestError, CapabilityNotFoundError

_SEARCH_RESPONSE = [
    {"display_name": "Tokyo, Japan", "lat": "35.6895", "lon": "139.6917", "type": "city"}
]
_REVERSE_RESPONSE = {"display_name": "Shibuya, Tokyo, Japan", "type": "suburb"}


class TestGeocodingAdapterForward(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.adapter = GeocodingAdapter(APIRegistryConfig())

    async def test_geocode_success(self) -> None:
        with patch("api_registry.adapters.geocoding.fetch_json", new_callable=AsyncMock, return_value=_SEARCH_RESPONSE):
            result = await self.adapter.geocode("Tokyo")
        self.assertEqual(result.display_name, "Tokyo, Japan")
        self.assertAlmostEqual(result.latitude, 35.6895)
        self.assertAlmostEqual(result.longitude, 139.6917)

    async def test_empty_query_raises_bad_request_without_network_call(self) -> None:
        with patch("api_registry.adapters.geocoding.fetch_json", new_callable=AsyncMock) as mock_fetch:
            with self.assertRaises(CapabilityBadRequestError):
                await self.adapter.geocode("")
            mock_fetch.assert_not_called()

    async def test_no_results_raises_not_found(self) -> None:
        with patch("api_registry.adapters.geocoding.fetch_json", new_callable=AsyncMock, return_value=[]):
            with self.assertRaises(CapabilityNotFoundError):
                await self.adapter.geocode("Nowhereville12345")

    async def test_sends_identifying_user_agent_header(self) -> None:
        cfg = APIRegistryConfig(contact="asa@example.com")
        adapter = GeocodingAdapter(cfg)
        with patch("api_registry.adapters.geocoding.fetch_json", new_callable=AsyncMock, return_value=_SEARCH_RESPONSE) as mock_fetch:
            await adapter.geocode("Tokyo")
        sent_headers = mock_fetch.call_args.kwargs.get("headers", {})
        self.assertIn("asa@example.com", sent_headers.get("User-Agent", ""))


class TestGeocodingAdapterReverse(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.adapter = GeocodingAdapter(APIRegistryConfig())

    async def test_reverse_geocode_success(self) -> None:
        with patch("api_registry.adapters.geocoding.fetch_json", new_callable=AsyncMock, return_value=_REVERSE_RESPONSE):
            result = await self.adapter.reverse_geocode(35.66, 139.70)
        self.assertEqual(result.display_name, "Shibuya, Tokyo, Japan")

    async def test_out_of_range_coordinates_raise_bad_request(self) -> None:
        with patch("api_registry.adapters.geocoding.fetch_json", new_callable=AsyncMock) as mock_fetch:
            with self.assertRaises(CapabilityBadRequestError):
                await self.adapter.reverse_geocode(999, 999)
            mock_fetch.assert_not_called()

    async def test_non_numeric_coordinates_raise_bad_request(self) -> None:
        with patch("api_registry.adapters.geocoding.fetch_json", new_callable=AsyncMock) as mock_fetch:
            with self.assertRaises(CapabilityBadRequestError):
                await self.adapter.reverse_geocode("not-a-number", 139.70)
            mock_fetch.assert_not_called()

    async def test_reverse_result_without_display_name_raises_not_found(self) -> None:
        with patch("api_registry.adapters.geocoding.fetch_json", new_callable=AsyncMock, return_value={}):
            with self.assertRaises(CapabilityNotFoundError):
                await self.adapter.reverse_geocode(0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
