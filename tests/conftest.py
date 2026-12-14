"""Pytest configuration for SAM test suite."""
from __future__ import annotations

import asyncio
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "asyncio: mark test as an async coroutine")


def pytest_pyfunc_call(pyfuncitem):
    """Run async def tests via asyncio.run() without requiring pytest-asyncio."""
    testfunction = pyfuncitem.obj
    if inspect.iscoroutinefunction(testfunction):
        funcargs = pyfuncitem.funcargs
        sig = inspect.signature(testfunction)
        kwargs = {name: funcargs[name] for name in sig.parameters if name in funcargs}
        asyncio.run(testfunction(**kwargs))
        return True
    return None
