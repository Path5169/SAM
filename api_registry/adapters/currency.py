"""Currency conversion adapter."""
from __future__ import annotations

from dataclasses import dataclass
import re

from api_registry.config import APIRegistryConfig
from api_registry.errors import CapabilityBadRequestError
from api_registry.http import TTLCache, fetch_json

_CODE_RE = re.compile(r"^[A-Za-z]{3}$")


@dataclass(frozen=True)
class CurrencyConversion:
    from_currency: str
    to_currency: str
    amount: float
    rate: float
    converted_amount: float
    as_of_date: str


class CurrencyAdapter:
    """Adapter for free currency exchange rates."""

    def __init__(self, config: APIRegistryConfig) -> None:
        self.config = config
        self._cache = TTLCache(ttl_s=1800.0)

    async def convert(self, amount: float | str | None, from_currency: str, to_currency: str) -> CurrencyConversion:
        if amount is None:
            amt = 1.0
        else:
            try:
                amt = float(amount)
            except (TypeError, ValueError) as exc:
                raise CapabilityBadRequestError(f"Invalid amount: {amount!r}") from exc
        if amt < 0:
            raise CapabilityBadRequestError("Amount must be non-negative.")

        src = (from_currency or "").strip().upper()
        dst = (to_currency or "").strip().upper()
        if not _CODE_RE.match(src) or not _CODE_RE.match(dst):
            raise CapabilityBadRequestError("Currency codes must be 3-letter ISO codes (e.g. USD, EUR).")

        cached = self._cache.get(f"{src}:{dst}")
        if cached is None:
            url = f"https://api.fxratesapi.com/latest/{src}/{dst}"
            data = await fetch_json(url, timeout_s=self.config.http_timeout_s)
            if "rate" in data:
                rate = float(data["rate"])
            elif isinstance(data.get("rates"), dict) and dst in data["rates"]:
                rate = float(data["rates"][dst])
            else:
                raise CapabilityBadRequestError(f"Unsupported currency pair {src}/{dst}.")
            as_of = str(data.get("date") or "")
            cached = (rate, as_of)
            self._cache.set(f"{src}:{dst}", cached)
        else:
            rate, as_of = cached

        return CurrencyConversion(
            from_currency=src,
            to_currency=dst,
            amount=amt,
            rate=rate,
            converted_amount=round(amt * rate, 6),
            as_of_date=as_of,
        )
