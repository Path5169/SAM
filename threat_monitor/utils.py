"""Python port of threat_monitor/utils/uuid.ts."""

from __future__ import annotations

import random
import time

_counter = 0


def generate_id() -> str:
    global _counter
    ts = _base36(int(time.time() * 1000))
    rnd = "".join(random.choice("0123456789abcdefghijklmnopqrstuvwxyz") for _ in range(6))
    _counter += 1
    seq = _base36(_counter).rjust(4, "0")
    return f"{ts}-{rnd}-{seq}"


def _base36(n: int) -> str:
    if n == 0:
        return "0"
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    out = []
    n = abs(n)
    while n:
        n, r = divmod(n, 36)
        out.append(digits[r])
    return "".join(reversed(out))
