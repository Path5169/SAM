"""Lightweight local web research engine for background research jobs."""
from __future__ import annotations

import asyncio
import html
import re
import urllib.parse
import urllib.request
from typing import Any


class WebResearchEngine:
    """Performs bounded, opt-in web search and page text extraction."""

    def __init__(self, timeout: float = 10.0) -> None:
        self.timeout = timeout

    async def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
        try:
            raw_html = await self.fetch_page(url)
        except Exception:
            return []
        results: list[dict[str, Any]] = []
        for match in re.finditer(
            r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
            raw_html,
            re.IGNORECASE | re.DOTALL,
        ):
            href = html.unescape(match.group(1))
            title = re.sub(r"<[^>]+>", "", html.unescape(match.group(2))).strip()
            if title and href:
                results.append({"title": title, "url": href})
            if len(results) >= max_results:
                break
        return results

    async def fetch_page(self, url: str) -> str:
        def _get() -> str:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "SAM-LocalAssistant/1.0"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")

        raw = await asyncio.to_thread(_get)
        text = re.sub(r"<script\b[^>]*>.*?</script>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"<style\b[^>]*>.*?</style>", " ", text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"<[^>]+>", " ", text)
        return re.sub(r"\s+", " ", html.unescape(text)).strip()
