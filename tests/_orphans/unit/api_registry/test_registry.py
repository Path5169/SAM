from __future__ import annotations

import unittest

from api_registry.registry import APIRegistry, CapabilityAlreadyRegisteredError, CapabilityDescriptor


class TestAPIRegistry(unittest.TestCase):
    def test_register_and_get(self) -> None:
        reg = APIRegistry()
        desc = CapabilityDescriptor(id="weather", label="weather service", adapter=object())
        reg.register(desc)
        self.assertIs(reg.get("weather"), desc)

    def test_get_missing_returns_none(self) -> None:
        reg = APIRegistry()
        self.assertIsNone(reg.get("nonexistent"))

    def test_duplicate_registration_raises(self) -> None:
        reg = APIRegistry()
        reg.register(CapabilityDescriptor(id="weather", label="weather service", adapter=object()))
        with self.assertRaises(CapabilityAlreadyRegisteredError):
            reg.register(CapabilityDescriptor(id="weather", label="weather service (dup)", adapter=object()))

    def test_breaker_for_registered_capability(self) -> None:
        reg = APIRegistry()
        reg.register(CapabilityDescriptor(id="weather", label="weather service", adapter=object()))
        breaker = reg.breaker_for("weather")
        self.assertTrue(breaker.allow())  # starts CLOSED

    def test_breaker_for_unregistered_capability_raises_keyerror(self) -> None:
        reg = APIRegistry()
        with self.assertRaises(KeyError):
            reg.breaker_for("nonexistent")

    def test_all_capabilities_returns_every_registered_descriptor(self) -> None:
        reg = APIRegistry()
        reg.register(CapabilityDescriptor(id="weather", label="weather service", adapter=object()))
        reg.register(CapabilityDescriptor(id="dictionary", label="dictionary", adapter=object()))
        ids = {d.id for d in reg.all_capabilities()}
        self.assertEqual(ids, {"weather", "dictionary"})

    def test_status_reflects_circuit_breaker_state(self) -> None:
        reg = APIRegistry()
        reg.register(CapabilityDescriptor(id="weather", label="weather service", adapter=object(), requires_key=False))
        breaker = reg.breaker_for("weather")
        breaker.failure(RuntimeError("x"))
        breaker.failure(RuntimeError("x"))
        breaker.failure(RuntimeError("x"))  # threshold default is 3 -> OPEN
        status = reg.status()
        self.assertEqual(len(status), 1)
        self.assertEqual(status[0]["id"], "weather")
        self.assertEqual(status[0]["circuit"]["state"], "OPEN")


if __name__ == "__main__":
    unittest.main()
