"""RSS News feed adapter."""
from __future__ import annotations

from dataclasses import dataclass
import html
import re
import xml.etree.ElementTree as ET

from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityError, CapabilityUnavailableError
from api_registry.http import TTLCache, fetch_text

_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(text: str) -> str:
    return _TAG_RE.sub("", html.unescape(text or "")).strip()


@dataclass(frozen=True)
class NewsHeadline:
    title: str
    link: str
    summary: str
    published: str | None = None


@dataclass(frozen=True)
class NewsHeadlines:
    headlines: list[NewsHeadline]
    topic_filter: str | None = None
    source_feed: str | None = None


class NewsAdapter:
    """Adapter for RSS news feeds."""

    def __init__(self, config: APIRegistryConfig) -> None:
        self.config = config
        self._cache = TTLCache(ttl_s=300.0)

    async def get_headlines(self, topic: str | None = None, limit: int = 10) -> NewsHeadlines:
        urls = list(getattr(self.config, "news_feed_urls", None) or [])
        if not urls:
            raise CapabilityUnavailableError("No news feed URLs configured.")
        limit = max(1, min(int(limit), 25))
        topic_clean = (topic or "").strip() or None

        items: list[NewsHeadline] = []
        failed_feeds = 0
        source_feed: str | None = None
        for url in urls:
            try:
                xml_text = self._cache.get(url)
                if xml_text is None:
                    xml_text = await fetch_text(url, timeout_s=self.config.http_timeout_s)
                    self._cache.set(url, xml_text)
                root = ET.fromstring(xml_text)
            except (CapabilityError, ET.ParseError):
                failed_feeds += 1
                continue
            source_feed = source_feed or url
            for item in root.findall(".//item"):
                title = _strip_html(item.findtext("title") or "")
                link = (item.findtext("link") or "").strip()
                summary = _strip_html(item.findtext("description") or "")
                published = (item.findtext("pubDate") or "").strip() or None
                if not title:
                    continue
                if topic_clean and topic_clean.lower() not in f"{title} {summary}".lower():
                    continue
                items.append(NewsHeadline(title=title, link=link, summary=summary, published=published))
                if len(items) >= limit:
                    break
            if len(items) >= limit:
                break

        if not items and failed_feeds == len(urls):
            raise CapabilityUnavailableError("Failed to fetch or parse configured news feeds.")
        return NewsHeadlines(headlines=items[:limit], topic_filter=topic_clean, source_feed=source_feed)
