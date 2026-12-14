from __future__ import annotations

import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html import unescape


@dataclass(frozen=True)
class TrendItem:
    title: str
    traffic: int | None
    url: str | None
    score: float
    source: str = "google_trends_daily_rss"


class TrendEngine:
    """Small dependency-free trend backend using Google's public daily Trends RSS feed.

    It is intentionally a signal source, not a claim that a topic is viral. Scores are
    relative to the returned feed and should be combined with channel-specific evidence.
    """

    def __init__(self, *, geo: str = "IN", timeout_s: float = 8.0):
        self.geo = geo.upper()
        self.timeout_s = timeout_s

    def fetch(self) -> list[TrendItem]:
        url = "https://trends.google.com/trendingsearches/daily/rss?" + urllib.parse.urlencode({"geo": self.geo})
        req = urllib.request.Request(url, headers={"User-Agent": "SAM-YouTubeStudio/1.0"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
            root = ET.fromstring(response.read())
        ns = {"ht": "https://trends.google.com/trendingsearches/daily"}
        items: list[TrendItem] = []
        raw_scores: list[float] = []
        for item in root.findall(".//item"):
            title = unescape((item.findtext("title") or "").strip())
            if not title:
                continue
            traffic_text = item.findtext("ht:approx_traffic", namespaces=ns) or ""
            digits = re.sub(r"[^0-9]", "", traffic_text)
            traffic = int(digits) if digits else None
            raw_scores.append(float(traffic or 0))
            items.append(TrendItem(title=title, traffic=traffic, url=item.findtext("link"), score=0.0))
        maximum = max(raw_scores, default=1.0) or 1.0
        return [TrendItem(i.title, i.traffic, i.url, round((i.traffic or 0) / maximum * 100, 2)) for i in items]

    def search(self, topic: str, *, limit: int = 10) -> list[TrendItem]:
        topic = topic.strip()
        if not topic:
            raise ValueError("topic must be non-empty")
        terms = {t.lower() for t in re.findall(r"[\w]+", topic.lower()) if len(t) > 2}
        scored: list[TrendItem] = []
        for item in self.fetch():
            title_terms = set(re.findall(r"[\w]+", item.title.lower()))
            overlap = len(terms & title_terms)
            relevance = overlap / max(1, len(terms))
            if overlap:
                score = round(item.score * (0.5 + 0.5 * relevance), 2)
                scored.append(TrendItem(item.title, item.traffic, item.url, score, item.source))
        return sorted(scored, key=lambda x: x.score, reverse=True)[: max(1, min(limit, 50))]
