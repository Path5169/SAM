from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from config.app_paths import data_root


class TrendStore:
    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path or (data_root() / "youtube_studio.db"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as c:
            c.execute("""CREATE TABLE IF NOT EXISTS trend_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL, title TEXT NOT NULL, traffic INTEGER,
                score REAL NOT NULL, url TEXT, source TEXT NOT NULL, observed_at REAL NOT NULL
            )""")

    def record(self, *, topic: str, title: str, traffic: int | None, score: float, url: str | None, source: str) -> None:
        with sqlite3.connect(self.db_path) as c:
            c.execute("INSERT INTO trend_history(topic,title,traffic,score,url,source,observed_at) VALUES(?,?,?,?,?,?,?)",
                      (topic, title, traffic, score, url, source, time.time()))

    def history(self, topic: str, limit: int = 50) -> list[dict]:
        with sqlite3.connect(self.db_path) as c:
            c.row_factory = sqlite3.Row
            rows = c.execute("SELECT topic,title,traffic,score,url,source,observed_at FROM trend_history WHERE topic=? ORDER BY observed_at DESC LIMIT ?",
                             (topic, max(1, min(int(limit), 500)))).fetchall()
        return [dict(r) for r in rows]
