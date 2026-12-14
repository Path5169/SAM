from __future__ import annotations

from .publisher import YouTubePublisher


class YouTubeAnalytics:
    def __init__(self, publisher: YouTubePublisher):
        self.publisher = publisher

    def video(self, video_id: str) -> dict:
        if not video_id.strip():
            raise ValueError("video_id is required")
        return self.publisher.stats(video_id)
