from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from api_registry.adapters.currency import CurrencyAdapter
from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityBadRequestError

_RATE_RESPONSE = {"date": "2026-08-14", "base": "USD", "quote": "EUR", "rate": 0.87}


class TestCurrencyAdapter(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.adapter = CurrencyAdapter(APIRegistryConfig())

    async def test_convert_success(self) -> None:
        with patch("api_registry.adapters.currency.fetch_json", new_callable=AsyncMock, return_value=_RATE_RESPONSE):
            result = await self.adapter.convert(100, "usd", "eur")
        self.assertEqual(result.from_currency, "USD")
        self.assertEqual(result.to_currency, "EUR")
        self.assertEqual(result.converted_amount, 87.0)
        self.assertEqual(result.as_of_date, "2026-08-14")

    async def test_amount_defaults_to_one(self) -> None:
        with patch("api_registry.adapters.currency.fetch_json", new_callable=AsyncMock, return_value=_RATE_RESPONSE):
            result = await self.adapter.convert(None, "USD", "EUR")
        self.assertEqual(result.amount, 1.0)
        self.assertEqual(result.converted_amount, 0.87)

    async def test_invalid_currency_code_raises_bad_request_without_network_call(self) -> None:
        with patch("api_registry.adapters.currency.fetch_json", new_callable=AsyncMock) as mock_fetch:
            with self.assertRaises(CapabilityBadRequestError):
                await self.adapter.convert(10, "dollars", "EUR")
            mock_fetch.assert_not_called()

    async def test_negative_amount_raises_bad_request(self) -> None:
        with patch("api_registry.adapters.currency.fetch_json", new_callable=AsyncMock) as mock_fetch:
            with self.assertRaises(CapabilityBadRequestError):
                await self.adapter.convert(-5, "USD", "EUR")
            mock_fetch.assert_not_called()

    async def test_non_numeric_amount_raises_bad_request(self) -> None:
        with patch("api_registry.adapters.currency.fetch_json", new_callable=AsyncMock) as mock_fetch:
            with self.assertRaises(CapabilityBadRequestError):
                await self.adapter.convert("a lot", "USD", "EUR")
            mock_fetch.assert_not_called()

    async def test_currency_codes_are_uppercased(self) -> None:
        with patch("api_registry.adapters.currency.fetch_json", new_callable=AsyncMock, return_value=_RATE_RESPONSE) as mock_fetch:
            await self.adapter.convert(1, "usd", "eur")
        called_url = mock_fetch.call_args.args[0]
        self.assertIn("/USD/EUR", called_url)

    async def test_rate_is_cached_for_same_pair(self) -> None:
        with patch(
            "api_registry.adapters.currency.fetch_json", new_callable=AsyncMock, return_value=_RATE_RESPONSE
        ) as mock_fetch:
            await self.adapter.convert(10, "USD", "EUR")
            await self.adapter.convert(20, "USD", "EUR")
        self.assertEqual(mock_fetch.call_count, 1)


if __name__ == "__main__":
    unittest.main()
