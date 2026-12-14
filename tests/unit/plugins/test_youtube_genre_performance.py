from __future__ import annotations

import pytest

from plugins.youtube_studio.backends.genre_performance import (
    GenreNotRecognized, GenrePerformanceEngine, GenrePerformanceError,
)


def _fake_fetch_json(responses):
    """responses: dict keyed by ('search', category_id) or ('videos', tuple(ids))."""
    def fetch(url: str, params: dict) -> dict:
        if url.endswith("/search"):
            return responses[("search", params["videoCategoryId"])]
        assert url.endswith("/videos")
        return responses[("videos", tuple(params["id"].split(",")))]
    return fetch


def _video_item(video_id, title, views, channel="Some Channel"):
    return {
        "id": video_id,
        "snippet": {"title": title, "channelTitle": channel, "publishedAt": "2026-09-01T00:00:00Z"},
        "statistics": {"viewCount": str(views), "likeCount": "10", "commentCount": "2"},
    }


def test_unrecognized_genre_raises_without_explicit_category_id():
    engine = GenrePerformanceEngine(api_key="key", fetch_json=lambda *a: {})
    with pytest.raises(GenreNotRecognized):
        engine.genre_report("underwater_basket_weaving")


def test_missing_api_key_raises():
    with pytest.raises(GenrePerformanceError):
        GenrePerformanceEngine(api_key="")


def test_genre_report_aggregates_views_and_sorts_top_videos():
    responses = {
        ("search", "20"): {"items": [{"id": {"videoId": "a"}}, {"id": {"videoId": "b"}}]},
        ("videos", ("a", "b")): {"items": [
            _video_item("a", "Big Gaming Moment", 1000),
            _video_item("b", "Bigger Gaming Moment", 5000),
        ]},
    }
    engine = GenrePerformanceEngine(api_key="key", fetch_json=_fake_fetch_json(responses))
    report = engine.genre_report("gaming")

    assert report.category_id == "20"
    assert report.sample_size == 2
    assert report.average_views == 3000.0
    assert report.top_videos[0].video_id == "b"  # higher views first
    assert report.top_videos[0].view_count == 5000


def test_rank_genres_orders_by_average_views_descending():
    responses = {
        ("search", "20"): {"items": [{"id": {"videoId": "a"}}]},
        ("videos", ("a",)): {"items": [_video_item("a", "Gaming video", 100)]},
        ("search", "10"): {"items": [{"id": {"videoId": "m"}}]},
        ("videos", ("m",)): {"items": [_video_item("m", "Music video", 9000)]},
    }
    engine = GenrePerformanceEngine(api_key="key", fetch_json=_fake_fetch_json(responses))
    ranked = engine.rank_genres(["gaming", "music"])

    assert [r.genre for r in ranked] == ["music", "gaming"]


def test_explicit_category_id_overrides_genre_name_lookup():
    responses = {
        ("search", "999"): {"items": []},
        ("videos", ()): {"items": []},
    }
    engine = GenrePerformanceEngine(api_key="key", fetch_json=_fake_fetch_json(responses))
    report = engine.genre_report("made_up_name", category_id="999")
    assert report.category_id == "999"
    assert report.sample_size == 0
    assert report.average_views == 0.0


@pytest.mark.asyncio
async def test_research_by_genre_capability_recommends_highest_average(monkeypatch):
    """End-to-end through the actual plugin capability, not just the backend."""
    from plugins.youtube_studio import plugin as plugin_module

    class FakeEngine:
        def __init__(self, *, api_key, region="US"):
            assert api_key == "test-key"

        def rank_genres(self, genres, **kwargs):
            from plugins.youtube_studio.backends.genre_performance import GenreReport, VideoPerformance
            return [
                GenreReport(
                    genre="music", category_id="10", sample_size=1,
                    average_views=9000.0, median_views=9000.0,
                    top_videos=[VideoPerformance("m", "Music video", "Chan", 9000, 10, 2, "2026-09-01T00:00:00Z")],
                ),
                GenreReport(genre="gaming", category_id="20", sample_size=1, average_views=100.0, median_views=100.0),
            ]

    monkeypatch.setattr(
        "plugins.youtube_studio.backends.genre_performance.GenrePerformanceEngine", FakeEngine,
    )
    result = await plugin_module.research_by_genre(genres=["gaming", "music"], api_key="test-key")

    assert result["recommended_genre"] == "music"
    assert result["genres"][0]["average_views"] == 9000.0
    assert result["genres"][0]["top_videos"][0]["video_id"] == "m"


@pytest.mark.asyncio
async def test_research_by_genre_requires_at_least_one_genre():
    from plugins.youtube_studio.plugin import research_by_genre
    with pytest.raises(ValueError, match="at least one genre"):
        await research_by_genre(genres=[])
