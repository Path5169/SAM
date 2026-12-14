from __future__ import annotations

import unittest
from unittest.mock import patch

from api_registry.config import load_api_registry_config

_ALL_SAM_API_VARS = [
    "SAM_API_TOOLS_ENABLED", "SAM_API_HTTP_TIMEOUT_S", "SAM_API_USER_AGENT",
    "SAM_API_CONTACT", "SAM_API_WEATHER_ENABLED", "SAM_API_GEOCODING_ENABLED",
    "SAM_API_DICTIONARY_ENABLED", "SAM_API_CURRENCY_ENABLED",
    "SAM_API_ASTRONOMY_ENABLED", "SAM_API_NEWS_ENABLED", "SAM_API_NASA_KEY",
    "SAM_API_NEWS_FEEDS",
]


def _clean_env(overrides: dict) -> dict:
    """Base os.environ with every SAM_API_* var removed, then overrides
    applied -- used via patch.dict so the real environment is restored
    after each test regardless of what's set on the host running these."""
    import os
    base = dict(os.environ)
    for key in _ALL_SAM_API_VARS:
        base.pop(key, None)
    base.update(overrides)
    return base


class TestLoadApiRegistryConfig(unittest.TestCase):
    def test_defaults_with_no_env_vars_set(self) -> None:
        with patch.dict("os.environ", _clean_env({}), clear=True):
            cfg = load_api_registry_config()
        self.assertTrue(cfg.enabled)
        self.assertTrue(cfg.weather_enabled)
        self.assertTrue(cfg.geocoding_enabled)
        self.assertTrue(cfg.dictionary_enabled)
        self.assertTrue(cfg.currency_enabled)
        self.assertTrue(cfg.astronomy_enabled)
        self.assertTrue(cfg.news_enabled)
        self.assertEqual(cfg.nasa_api_key, "DEMO_KEY")
        self.assertEqual(cfg.news_feed_urls, ["https://feeds.bbci.co.uk/news/rss.xml"])
        self.assertEqual(cfg.http_timeout_s, 10.0)

    def test_master_switch_disables_everything(self) -> None:
        with patch.dict("os.environ", _clean_env({"SAM_API_TOOLS_ENABLED": "false"}), clear=True):
            cfg = load_api_registry_config()
        self.assertFalse(cfg.enabled)
        self.assertFalse(cfg.capability_enabled("weather"))

    def test_individual_capability_can_be_disabled(self) -> None:
        with patch.dict("os.environ", _clean_env({"SAM_API_WEATHER_ENABLED": "false"}), clear=True):
            cfg = load_api_registry_config()
        self.assertFalse(cfg.weather_enabled)
        self.assertTrue(cfg.dictionary_enabled)  # unaffected
        self.assertFalse(cfg.capability_enabled("weather"))
        self.assertTrue(cfg.capability_enabled("dictionary"))

    def test_bool_parsing_accepts_common_true_values(self) -> None:
        for value in ("1", "true", "True", "yes", "on"):
            with patch.dict("os.environ", _clean_env({"SAM_API_WEATHER_ENABLED": value}), clear=True):
                cfg = load_api_registry_config()
            self.assertTrue(cfg.weather_enabled, f"expected {value!r} to parse as True")

    def test_bool_parsing_accepts_common_false_values(self) -> None:
        for value in ("0", "false", "False", "no", "off"):
            with patch.dict("os.environ", _clean_env({"SAM_API_WEATHER_ENABLED": value}), clear=True):
                cfg = load_api_registry_config()
            self.assertFalse(cfg.weather_enabled, f"expected {value!r} to parse as False")

    def test_custom_nasa_key_overrides_demo_key(self) -> None:
        with patch.dict("os.environ", _clean_env({"SAM_API_NASA_KEY": "myrealkey"}), clear=True):
            cfg = load_api_registry_config()
        self.assertEqual(cfg.nasa_api_key, "myrealkey")

    def test_news_feeds_csv_is_split_and_trimmed(self) -> None:
        raw = "https://a.example/rss.xml, https://b.example/rss.xml ,https://c.example/rss.xml"
        with patch.dict("os.environ", _clean_env({"SAM_API_NEWS_FEEDS": raw}), clear=True):
            cfg = load_api_registry_config()
        self.assertEqual(
            cfg.news_feed_urls,
            ["https://a.example/rss.xml", "https://b.example/rss.xml", "https://c.example/rss.xml"],
        )

    def test_invalid_timeout_falls_back_to_default(self) -> None:
        with patch.dict("os.environ", _clean_env({"SAM_API_HTTP_TIMEOUT_S": "not-a-number"}), clear=True):
            cfg = load_api_registry_config()
        self.assertEqual(cfg.http_timeout_s, 10.0)

    def test_identifying_user_agent_without_contact(self) -> None:
        with patch.dict("os.environ", _clean_env({}), clear=True):
            cfg = load_api_registry_config()
        self.assertNotIn("contact", cfg.identifying_user_agent().lower())

    def test_identifying_user_agent_with_contact(self) -> None:
        with patch.dict("os.environ", _clean_env({"SAM_API_CONTACT": "asa@example.com"}), clear=True):
            cfg = load_api_registry_config()
        self.assertIn("asa@example.com", cfg.identifying_user_agent())


if __name__ == "__main__":
    unittest.main()
