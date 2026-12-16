from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from api_registry.adapters.dictionary import DictionaryAdapter
from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityBadRequestError, CapabilityNotFoundError

_ENTRY_RESPONSE = [
    {
        "word": "ephemeral",
        "phonetic": "/\u026a\u02c8f\u025bm(\u0259)r\u0259l/",
        "phonetics": [{"text": "/\u026a\u02c8f\u025bm(\u0259)r\u0259l/", "audio": "https://example.com/a.mp3"}],
        "meanings": [
            {
                "partOfSpeech": "adjective",
                "definitions": [
                    {"definition": "Lasting for a very short time.", "example": "fashions are ephemeral"},
                    {"definition": "Living or lasting only for a short time.", "example": None},
                    {"definition": "A third definition beyond the cap.", "example": None},
                ],
            },
            {
                "partOfSpeech": "noun",
                "definitions": [{"definition": "A thing that lasts a short time.", "example": None}],
            },
        ],
    }
]


class TestDictionaryAdapter(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.adapter = DictionaryAdapter(APIRegistryConfig())

    async def test_define_success(self) -> None:
        with patch("api_registry.adapters.dictionary.fetch_json", new_callable=AsyncMock, return_value=_ENTRY_RESPONSE):
            entry = await self.adapter.define("ephemeral")
        self.assertEqual(entry.word, "ephemeral")
        self.assertTrue(entry.phonetic)
        self.assertEqual(len(entry.meanings), 2)
        # capped at _MAX_DEFINITIONS_PER_MEANING=2 even though 3 were returned
        self.assertEqual(len(entry.meanings[0].definitions), 2)
        self.assertEqual(entry.meanings[0].example, "fashions are ephemeral")

    async def test_word_not_found_raises_capability_not_found(self) -> None:
        with patch(
            "api_registry.adapters.dictionary.fetch_json",
            new_callable=AsyncMock,
            side_effect=CapabilityNotFoundError(),
        ):
            with self.assertRaises(CapabilityNotFoundError) as ctx:
                await self.adapter.define("asdfqwerty")
        self.assertIn("asdfqwerty", str(ctx.exception))

    async def test_empty_word_raises_bad_request_without_network_call(self) -> None:
        with patch("api_registry.adapters.dictionary.fetch_json", new_callable=AsyncMock) as mock_fetch:
            with self.assertRaises(CapabilityBadRequestError):
                await self.adapter.define("  ")
            mock_fetch.assert_not_called()

    async def test_multi_word_phrase_raises_bad_request(self) -> None:
        with patch("api_registry.adapters.dictionary.fetch_json", new_callable=AsyncMock) as mock_fetch:
            with self.assertRaises(CapabilityBadRequestError):
                await self.adapter.define("multiple words here")
            mock_fetch.assert_not_called()

    async def test_result_is_cached(self) -> None:
        with patch(
            "api_registry.adapters.dictionary.fetch_json", new_callable=AsyncMock, return_value=_ENTRY_RESPONSE
        ) as mock_fetch:
            await self.adapter.define("ephemeral")
            await self.adapter.define("Ephemeral")  # case-insensitive cache key
        self.assertEqual(mock_fetch.call_count, 1)


if __name__ == "__main__":
    unittest.main()
