from __future__ import annotations

import unittest

from api_registry.errors import (
    CapabilityBadRequestError,
    CapabilityDisabledError,
    CapabilityError,
    CapabilityNotFoundError,
    CapabilityRateLimitedError,
    CapabilityTimeoutError,
    CapabilityUnavailableError,
    friendly_message,
)


class TestFriendlyMessage(unittest.TestCase):
    def test_disabled_mentions_not_enabled(self) -> None:
        msg = friendly_message("weather service", CapabilityDisabledError())
        self.assertIn("weather service", msg)
        self.assertIn("enabled", msg)

    def test_bad_request_uses_custom_text_when_given(self) -> None:
        msg = friendly_message("dictionary", CapabilityBadRequestError("Currencies need to be 3-letter codes."))
        self.assertEqual(msg, "Currencies need to be 3-letter codes.")

    def test_bad_request_falls_back_when_no_text(self) -> None:
        msg = friendly_message("dictionary", CapabilityBadRequestError())
        self.assertIn("dictionary", msg)

    def test_not_found_uses_custom_text_when_given(self) -> None:
        msg = friendly_message("dictionary", CapabilityNotFoundError('No entry for "asdf".'))
        self.assertEqual(msg, 'No entry for "asdf".')

    def test_rate_limited_message(self) -> None:
        msg = friendly_message("location lookup service", CapabilityRateLimitedError())
        self.assertIn("location lookup service", msg)
        self.assertIn("slow down", msg.lower())

    def test_timeout_message(self) -> None:
        msg = friendly_message("weather service", CapabilityTimeoutError())
        self.assertIn("weather service", msg)
        self.assertIn("took too long", msg.lower())

    def test_unavailable_message(self) -> None:
        msg = friendly_message("news feed", CapabilityUnavailableError())
        self.assertIn("news feed", msg)
        self.assertIn("isn't responding", msg.lower())

    def test_unknown_capability_error_still_produces_a_sentence(self) -> None:
        # A bare CapabilityError (not one of the specific subclasses) must
        # still produce readable text, never raise or return an empty string.
        msg = friendly_message("astronomy service", CapabilityError("something obscure"))
        self.assertTrue(msg)
        self.assertIn("astronomy service", msg)

    def test_message_never_contains_raw_exception_repr(self) -> None:
        # Guards against accidentally leaking exception internals (which
        # could include a sanitized-but-still-technical string) into the
        # user-facing sentence for the generic fallback path.
        exc = CapabilityError("http://example.com/secret?token=abc123")
        msg = friendly_message("weather service", exc)
        self.assertNotIn("token=abc123", msg)


if __name__ == "__main__":
    unittest.main()
