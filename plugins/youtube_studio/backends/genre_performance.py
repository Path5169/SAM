"""
plugins/youtube_studio/backends/genre_performance.py

Answers a different question than trends.py: not "what's a rising search
term right now" (Google Trends daily RSS -- no view-count or genre signal at
all), but "within these candidate genres, which one is actually getting more
views on YouTube right now, and what do its top videos have in common."

Uses the official YouTube Data API v3 (search.list + videos.list) with a
plain API key -- no OAuth needed, since this only reads public video
statistics. (Uploading and reading stats for your *own* video already use
OAuth via YouTubePublisher/YouTubeAnalytics for exactly that reason --
that's a materially different, account-specific operation.) Dependency-free
(urllib), matching trends.py's own style, so genre research doesn't pull in
the google-api-python-client stack that publishing opts into.
"""
from __future__ import annotations

import json
import statistics
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional

_API_ROOT = "https://www.googleapis.com/youtube/v3"

# YouTube's own category taxonomy has no "finance" or "gaming" *names* --
# only numeric videoCategoryId values, fixed by YouTube, not by this project.
# This is a best-effort convenience mapping for the genre words people
# actually say; an unrecognized name raises GenreNotRecognized rather than
# silently guessing, and an explicit category_id always works regardless of
# this table.
GENRE_CATEGORY_IDS: dict[str, str] = {
    "gaming": "20",
    "music": "10",
    "sports": "17",
    "news": "25",
    "education": "27",
    "howto": "26",
    "how-to": "26",
    "lifestyle": "26",
    "tech": "28",
    "technology": "28",
    "science": "28",
    "entertainment": "24",
    "comedy": "23",
    "film": "1",
    "movies": "1",
    "autos": "2",
    "travel": "19",
    "pets": "15",
    "animals": "15",
    "vlog": "22",
    "people_blogs": "22",
    "nonprofits": "29",
}


class GenrePerformanceError(RuntimeError):
    """Base error for this backend."""


class GenreNotRecognized(GenrePerformanceError):
    """A genre name has no entry in GENRE_CATEGORY_IDS and no explicit
    category_id override was given."""


@dataclass(frozen=True)
class VideoPerformance:
    video_id: str
    title: str
    channel_title: str
    view_count: int
    like_count: Optional[int]
    comment_count: Optional[int]
    published_at: str


@dataclass(frozen=True)
class GenreReport:
    genre: str
    category_id: str
    sample_size: int
    average_views: float
    median_views: float
    top_videos: list = field(default_factory=list)  # list[VideoPerformance]


def _default_fetch_json(url: str, params: dict) -> dict:
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": "SAM-YouTubeStudio/1.0"})
    with urllib.request.urlopen(req, timeout=10.0) as response:
        return json.loads(response.read().decode("utf-8"))


class GenrePerformanceEngine:
    """Ranks candidate genres by recent view performance and surfaces the
    top-performing videos within the winner, so a caller can point content
    generation (generate_script/create_video) at one specific high-performing
    genre instead of a generic "trending" topic.

    `fetch_json` is injectable as (url, params) -> dict, defaulting to a real
    YouTube Data API v3 call -- tests supply a fake so this never needs a
    live network call or a real API key.
    """

    def __init__(self, *, api_key: str, region: str = "US",
                 fetch_json: Callable[[str, dict], dict] = _default_fetch_json):
        if not api_key:
            raise GenrePerformanceError("YouTube API key is required (SAM_YOUTUBE_API_KEY)")
        self.api_key = api_key
        self.region = region.upper()
        self._fetch_json = fetch_json

    def _search_video_ids(self, category_id: str, *, published_after: Optional[str], limit: int) -> list:
        params = {
            "part": "id", "type": "video", "order": "viewCount",
            "videoCategoryId": category_id, "regionCode": self.region,
            "maxResults": max(1, min(limit, 50)), "key": self.api_key,
        }
        if published_after:
            params["publishedAfter"] = published_after
        data = self._fetch_json(f"{_API_ROOT}/search", params)
        return [item["id"]["videoId"] for item in data.get("items", []) if item.get("id", {}).get("videoId")]

    def _video_stats(self, video_ids: list) -> list:
        if not video_ids:
            return []
        params = {"part": "statistics,snippet", "id": ",".join(video_ids), "key": self.api_key}
        data = self._fetch_json(f"{_API_ROOT}/videos", params)
        out = []
        for item in data.get("items", []):
            stats = item.get("statistics", {})
            snippet = item.get("snippet", {})
            out.append(VideoPerformance(
                video_id=item["id"],
                title=snippet.get("title", ""),
                channel_title=snippet.get("channelTitle", ""),
                view_count=int(stats.get("viewCount", 0)),
                like_count=int(stats["likeCount"]) if "likeCount" in stats else None,
                comment_count=int(stats["commentCount"]) if "commentCount" in stats else None,
                published_at=snippet.get("publishedAt", ""),
            ))
        return out

    def genre_report(self, genre: str, *, category_id: Optional[str] = None,
                      published_after: Optional[str] = None, sample_size: int = 15) -> GenreReport:
        resolved_id = category_id or GENRE_CATEGORY_IDS.get(genre.strip().lower())
        if not resolved_id:
            raise GenreNotRecognized(
                f"genre {genre!r} isn't recognized -- pass an explicit category_id, "
                f"or use one of: {sorted(GENRE_CATEGORY_IDS)}"
            )
        ids = self._search_video_ids(resolved_id, published_after=published_after, limit=sample_size)
        videos = self._video_stats(ids)
        views = [v.view_count for v in videos]
        top = sorted(videos, key=lambda v: v.view_count, reverse=True)
        return GenreReport(
            genre=genre, category_id=resolved_id, sample_size=len(videos),
            average_views=round(statistics.mean(views), 1) if views else 0.0,
            median_views=round(statistics.median(views), 1) if views else 0.0,
            top_videos=top,
        )

    def rank_genres(self, genres: list, **kwargs) -> list:
        reports = [self.genre_report(g, **kwargs) for g in genres]
        return sorted(reports, key=lambda r: r.average_views, reverse=True)
