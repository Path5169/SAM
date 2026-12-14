from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from api_registry.adapters.news import NewsAdapter
from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityUnavailableError

_SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
<channel>
<title>Example News</title>
<item>
<title>Big Story Breaks Today</title>
<link>https://example.com/1</link>
<description>&lt;p&gt;Something happened, here are the details.&lt;/p&gt;</description>
<pubDate>Sat, 15 Aug 2026 08:00:00 GMT</pubDate>
</item>
<item>
<title>Tech Company Announces New Product</title>
<link>https://example.com/2</link>
<description>A new gadget was unveiled.</description>
<pubDate>Sat, 15 Aug 2026 07:00:00 GMT</pubDate>
</item>
<item>
<title>Sports Team Wins Championship</title>
<link>https://example.com/3</link>
<description>Fans celebrate the victory.</description>
<pubDate>Sat, 15 Aug 2026 06:00:00 GMT</pubDate>
</item>
</channel>
</rss>
"""

_MALFORMED_XML = "<rss><channel><item><title>oops"


class TestNewsAdapter(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.config = APIRegistryConfig(news_feed_urls=["https://feeds.example.com/rss.xml"])
        self.adapter = NewsAdapter(self.config)

    async def test_get_headlines_success(self) -> None:
        with patch("api_registry.adapters.news.fetch_text", new_callable=AsyncMock, return_value=_SAMPLE_RSS):
            result = await self.adapter.get_headlines()
        self.assertEqual(len(result.headlines), 3)
        self.assertEqual(result.headlines[0].title, "Big Story Breaks Today")

    async def test_html_stripped_from_summary(self) -> None:
        with patch("api_registry.adapters.news.fetch_text", new_callable=AsyncMock, return_value=_SAMPLE_RSS):
            result = await self.adapter.get_headlines()
        self.assertNotIn("<p>", result.headlines[0].summary)
        self.assertIn("Something happened", result.headlines[0].summary)

    async def test_limit_caps_results(self) -> None:
        with patch("api_registry.adapters.news.fetch_text", new_callable=AsyncMock, return_value=_SAMPLE_RSS):
            result = await self.adapter.get_headlines(limit=1)
        self.assertEqual(len(result.headlines), 1)

    async def test_topic_filter_matches_title_case_insensitive(self) -> None:
        with patch("api_registry.adapters.news.fetch_text", new_callable=AsyncMock, return_value=_SAMPLE_RSS):
            result = await self.adapter.get_headlines(topic="tech")
        self.assertEqual(len(result.headlines), 1)
        self.assertIn("Tech Company", result.headlines[0].title)

    async def test_topic_filter_with_no_matches_returns_empty_not_error(self) -> None:
        with patch("api_registry.adapters.news.fetch_text", new_callable=AsyncMock, return_value=_SAMPLE_RSS):
            result = await self.adapter.get_headlines(topic="astrophysics")
        self.assertEqual(result.headlines, [])

    async def test_falls_through_to_next_feed_when_first_fails(self) -> None:
        config = APIRegistryConfig(news_feed_urls=["https://down.example.com/rss.xml", "https://up.example.com/rss.xml"])
        adapter = NewsAdapter(config)

        async def _side_effect(url, **kwargs):
            if "down" in url:
                raise CapabilityUnavailableError()
            return _SAMPLE_RSS

        with patch("api_registry.adapters.news.fetch_text", new_callable=AsyncMock, side_effect=_side_effect):
            result = await adapter.get_headlines()
        self.assertEqual(result.source_feed, "https://up.example.com/rss.xml")
        self.assertEqual(len(result.headlines), 3)

    async def test_all_feeds_failing_raises_unavailable(self) -> None:
        with patch(
            "api_registry.adapters.news.fetch_text",
            new_callable=AsyncMock,
            side_effect=CapabilityUnavailableError(),
        ):
            with self.assertRaises(CapabilityUnavailableError):
                await self.adapter.get_headlines()

    async def test_malformed_xml_is_treated_as_a_failed_feed(self) -> None:
        with patch("api_registry.adapters.news.fetch_text", new_callable=AsyncMock, return_value=_MALFORMED_XML):
            with self.assertRaises(CapabilityUnavailableError):
                await self.adapter.get_headlines()

    async def test_result_is_cached(self) -> None:
        with patch(
            "api_registry.adapters.news.fetch_text", new_callable=AsyncMock, return_value=_SAMPLE_RSS
        ) as mock_fetch:
            await self.adapter.get_headlines()
            await self.adapter.get_headlines()
        self.assertEqual(mock_fetch.call_count, 1)


if __name__ == "__main__":
    unittest.main()
