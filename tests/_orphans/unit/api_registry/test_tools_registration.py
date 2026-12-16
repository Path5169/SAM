from __future__ import annotations

import unittest
import urllib.request
from unittest.mock import AsyncMock, patch

from agent_system.registry import ToolRegistry
from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityTimeoutError
from api_registry.tools import register_api_tools

_EXPECTED_TOOL_NAMES = {
    "api.weather",
    "api.geocode",
    "api.reverse_geocode",
    "api.dictionary",
    "api.currency_convert",
    "api.astronomy_picture",
    "api.news_headlines",
    "api.fetch_webpage",
}


class TestRegisterApiTools(unittest.TestCase):
    def test_registers_all_expected_tool_names_by_default(self) -> None:
        registry = ToolRegistry()
        names = register_api_tools(registry, APIRegistryConfig())
        self.assertEqual(set(names), _EXPECTED_TOOL_NAMES)
        for name in _EXPECTED_TOOL_NAMES:
            self.assertIsNotNone(registry.get(name))

    def test_every_registered_tool_has_read_only_risk_tier(self) -> None:
        registry = ToolRegistry()
        register_api_tools(registry, APIRegistryConfig())
        for name in _EXPECTED_TOOL_NAMES:
            self.assertEqual(registry.get(name).risk_tier, "read_only")

    def test_every_registered_tool_is_graduated_immediately(self) -> None:
        # These are builtin (not LLM-authored) tools -- they should be
        # usable right away, not stuck behind ToolAuthor's sandbox gate.
        registry = ToolRegistry()
        register_api_tools(registry, APIRegistryConfig())
        for name in _EXPECTED_TOOL_NAMES:
            self.assertTrue(registry.get(name).graduated)

    def test_disabling_one_capability_removes_only_its_tools(self) -> None:
        registry = ToolRegistry()
        cfg = APIRegistryConfig(weather_enabled=False)
        names = register_api_tools(registry, cfg)
        self.assertNotIn("api.weather", names)
        self.assertIn("api.dictionary", names)  # unaffected
        self.assertIn("api.geocode", names)

    def test_disabling_geocoding_removes_both_its_tools(self) -> None:
        registry = ToolRegistry()
        cfg = APIRegistryConfig(geocoding_enabled=False)
        names = register_api_tools(registry, cfg)
        self.assertNotIn("api.geocode", names)
        self.assertNotIn("api.reverse_geocode", names)

    def test_global_disable_registers_nothing(self) -> None:
        registry = ToolRegistry()
        cfg = APIRegistryConfig(enabled=False)
        names = register_api_tools(registry, cfg)
        self.assertEqual(names, [])
        self.assertEqual(len(registry.all()), 0)

    def test_construction_makes_no_network_calls(self) -> None:
        # Registering tools must be safe to call unconditionally at
        # startup (see agent_system/integration.py Step 3c) even with
        # zero network access -- constructing adapters must not itself
        # reach out to anything.
        registry = ToolRegistry()
        with patch.object(urllib.request, "urlopen", side_effect=AssertionError("network touched during construction")):
            names = register_api_tools(registry, APIRegistryConfig())
        self.assertEqual(set(names), _EXPECTED_TOOL_NAMES)

    def test_tool_catalog_entries_are_valid_json_schema_shape(self) -> None:
        registry = ToolRegistry()
        register_api_tools(registry, APIRegistryConfig())
        for entry in registry.catalog():
            self.assertIn("name", entry)
            self.assertIn("description", entry)
            self.assertEqual(entry["input_schema"]["type"], "object")

    def test_disabled_tools_are_not_in_describe_for_prompt_output(self) -> None:
        registry = ToolRegistry()
        cfg = APIRegistryConfig(news_enabled=False)
        register_api_tools(registry, cfg)
        prompt_text = registry.describe_for_prompt()
        self.assertNotIn("api.news_headlines", prompt_text)
        self.assertIn("api.weather", prompt_text)


class TestApiToolInvocation(unittest.IsolatedAsyncioTestCase):
    async def test_successful_invocation_returns_formatted_string(self) -> None:
        registry = ToolRegistry()
        register_api_tools(registry, APIRegistryConfig())
        geo_response = {"results": [{"latitude": 35.6895, "longitude": 139.6917, "name": "Tokyo", "country": "Japan"}]}
        forecast_response = {
            "current": {"temperature_2m": 22.0, "apparent_temperature": 22.0, "weather_code": 0,
                        "wind_speed_10m": 5.0, "relative_humidity_2m": 50},
            "daily": {"time": ["2026-08-15"], "weather_code": [0], "temperature_2m_max": [26.0],
                      "temperature_2m_min": [19.0], "precipitation_probability_max": [0]},
        }
        with patch(
            "api_registry.adapters.weather.fetch_json",
            new_callable=AsyncMock,
            side_effect=[geo_response, forecast_response],
        ):
            result = await registry.invoke("api.weather", location="Tokyo")
        self.assertIsInstance(result, str)
        self.assertIn("Tokyo", result)
        self.assertIn("clear sky", result)

    async def test_failure_returns_friendly_string_not_exception(self) -> None:
        registry = ToolRegistry()
        register_api_tools(registry, APIRegistryConfig())
        with patch(
            "api_registry.adapters.dictionary.fetch_json",
            new_callable=AsyncMock,
            side_effect=CapabilityTimeoutError(),
        ):
            result = await registry.invoke("api.dictionary", word="ephemeral")
        self.assertIsInstance(result, str)
        self.assertIn("dictionary", result.lower())
        self.assertIn("took too long", result.lower())

    async def test_circuit_breaker_opens_after_repeated_failures(self) -> None:
        registry = ToolRegistry()
        register_api_tools(registry, APIRegistryConfig())
        with patch(
            "api_registry.adapters.dictionary.fetch_json",
            new_callable=AsyncMock,
            side_effect=CapabilityTimeoutError(),
        ) as mock_fetch:
            # Default failure_threshold is 3 (see registry.APIRegistry.register).
            await registry.invoke("api.dictionary", word="one")
            await registry.invoke("api.dictionary", word="two")
            await registry.invoke("api.dictionary", word="three")
            self.assertEqual(mock_fetch.call_count, 3)

            fourth = await registry.invoke("api.dictionary", word="four")
            # Circuit is open now -- the fourth call must NOT reach the
            # adapter at all (mock_fetch call count stays at 3).
            self.assertEqual(mock_fetch.call_count, 3)
            self.assertIn("holding off", fourth.lower())

    async def test_bad_input_never_reaches_the_network(self) -> None:
        registry = ToolRegistry()
        register_api_tools(registry, APIRegistryConfig())
        with patch("api_registry.adapters.currency.fetch_json", new_callable=AsyncMock) as mock_fetch:
            result = await registry.invoke("api.currency_convert", from_currency="dollars", to_currency="EUR")
        mock_fetch.assert_not_called()
        self.assertIsInstance(result, str)
        self.assertIn("3-letter", result)


if __name__ == "__main__":
    unittest.main()
