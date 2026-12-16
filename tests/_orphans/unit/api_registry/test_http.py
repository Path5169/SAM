from __future__ import annotations

import time
import unittest
import urllib.error
from unittest.mock import patch

from api_registry.errors import (
    CapabilityBadRequestError,
    CapabilityNotFoundError,
    CapabilityRateLimitedError,
    CapabilityTimeoutError,
    CapabilityUnavailableError,
)
from api_registry.http import MinIntervalLimiter, TTLCache, fetch_json, sanitize_url_for_log


class TestSanitizeUrlForLog(unittest.TestCase):
    def test_redacts_known_sensitive_params(self) -> None:
        url = "https://api.nasa.gov/planetary/apod?api_key=SECRET123&date=2026-08-15"
        safe = sanitize_url_for_log(url)
        self.assertNotIn("SECRET123", safe)
        self.assertIn("date=2026-08-15", safe)

    def test_leaves_non_sensitive_params_untouched(self) -> None:
        url = "https://api.frankfurter.dev/v2/rate/USD/EUR"
        self.assertEqual(sanitize_url_for_log(url), url)

    def test_redacts_case_insensitively(self) -> None:
        url = "https://example.com/x?ApiKey=SECRET"
        safe = sanitize_url_for_log(url)
        self.assertNotIn("SECRET", safe)

    def test_malformed_input_does_not_raise(self) -> None:
        # sanitize_url_for_log must never itself become a crash site.
        result = sanitize_url_for_log("not a url at all :::")
        self.assertIsInstance(result, str)


class TestTTLCache(unittest.TestCase):
    def test_set_then_get_roundtrip(self) -> None:
        cache = TTLCache(ttl_s=60.0)
        cache.set("k", {"value": 42})
        self.assertEqual(cache.get("k"), {"value": 42})

    def test_missing_key_returns_none(self) -> None:
        cache = TTLCache(ttl_s=60.0)
        self.assertIsNone(cache.get("missing"))

    def test_expired_entry_returns_none(self) -> None:
        cache = TTLCache(ttl_s=0.01)
        cache.set("k", "v")
        time.sleep(0.05)
        self.assertIsNone(cache.get("k"))

    def test_evicts_when_full(self) -> None:
        cache = TTLCache(ttl_s=60.0, max_entries=3)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        cache.set("d", 4)  # over capacity -- one of a/b/c must be evicted
        self.assertEqual(len(cache._store), 3)
        self.assertEqual(cache.get("d"), 4)


class TestMinIntervalLimiter(unittest.IsolatedAsyncioTestCase):
    async def test_enforces_minimum_gap(self) -> None:
        limiter = MinIntervalLimiter(min_interval_s=0.1)
        start = time.monotonic()
        await limiter.wait()
        await limiter.wait()
        elapsed = time.monotonic() - start
        self.assertGreaterEqual(elapsed, 0.1)

    async def test_first_call_does_not_block(self) -> None:
        limiter = MinIntervalLimiter(min_interval_s=5.0)
        start = time.monotonic()
        await limiter.wait()
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 1.0)


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://example.com", code, "err", None, None)


class TestFetchJsonErrorMapping(unittest.IsolatedAsyncioTestCase):
    async def test_success_parses_json(self) -> None:
        with patch("api_registry.http._do_request", return_value=(200, b'{"ok": true}')):
            result = await fetch_json("https://example.com/x")
        self.assertEqual(result, {"ok": True})

    async def test_404_maps_to_not_found(self) -> None:
        with patch("api_registry.http._do_request", side_effect=_http_error(404)):
            with self.assertRaises(CapabilityNotFoundError):
                await fetch_json("https://example.com/x")

    async def test_429_maps_to_rate_limited(self) -> None:
        with patch("api_registry.http._do_request", side_effect=_http_error(429)):
            with self.assertRaises(CapabilityRateLimitedError):
                await fetch_json("https://example.com/x")

    async def test_422_maps_to_bad_request(self) -> None:
        with patch("api_registry.http._do_request", side_effect=_http_error(422)):
            with self.assertRaises(CapabilityBadRequestError):
                await fetch_json("https://example.com/x")

    async def test_400_maps_to_bad_request(self) -> None:
        with patch("api_registry.http._do_request", side_effect=_http_error(400)):
            with self.assertRaises(CapabilityBadRequestError):
                await fetch_json("https://example.com/x")

    async def test_500_maps_to_unavailable(self) -> None:
        with patch("api_registry.http._do_request", side_effect=_http_error(500)):
            with self.assertRaises(CapabilityUnavailableError):
                await fetch_json("https://example.com/x")

    async def test_network_error_maps_to_unavailable(self) -> None:
        with patch("api_registry.http._do_request", side_effect=urllib.error.URLError("no route")):
            with self.assertRaises(CapabilityUnavailableError):
                await fetch_json("https://example.com/x")

    async def test_malformed_json_maps_to_unavailable(self) -> None:
        with patch("api_registry.http._do_request", return_value=(200, b"not json{{{")):
            with self.assertRaises(CapabilityUnavailableError):
                await fetch_json("https://example.com/x")

    async def test_timeout_maps_to_capability_timeout(self) -> None:
        def _slow_request(*_args, **_kwargs):
            time.sleep(0.5)
            return (200, b"{}")

        # Exercises the real asyncio.wait_for timeout path (rather than
        # mocking wait_for itself), so nothing here needs to reach the
        # network -- _do_request is the only thing patched, and it just
        # sleeps past the deadline.
        with patch("api_registry.http._do_request", side_effect=_slow_request):
            with self.assertRaises(CapabilityTimeoutError):
                await fetch_json("https://example.com/x", timeout_s=0.05)


if __name__ == "__main__":
    unittest.main()
