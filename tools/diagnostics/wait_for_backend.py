"""Wait for SAM's authenticated WebSocket endpoint to become ready.

Usage: python tools/diagnostics/wait_for_backend.py [port] [timeout_seconds]

The probe completes SAM's real HMAC challenge-response handshake instead of
opening a socket and immediately closing it. That makes the launcher check
meaningful and avoids producing a misleading "auth handshake failed" warning
on every successful startup probe.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

# Running this file directly puts tools/diagnostics, not SAM's root, on
# sys.path. The authentication helper lives in the root-level hub package.
_SAM_ROOT = Path(__file__).resolve().parents[2]
if str(_SAM_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAM_ROOT))


_last_failure = "backend has not accepted a connection yet"


async def _check(port: int) -> bool:
    global _last_failure
    try:
        import websockets
        from hub.authority import get_or_create_master_key, make_auth_token
    except ImportError as exc:
        _last_failure = f"probe dependency unavailable: {type(exc).__name__}: {exc}"
        return False

    try:
        async with websockets.connect(
            f"ws://127.0.0.1:{port}",
            open_timeout=1,
            ping_interval=None,
        ) as ws:
            raw = await asyncio.wait_for(ws.recv(), timeout=2)
            challenge_msg = json.loads(raw)
            if challenge_msg.get("type") != "auth_challenge":
                _last_failure = f"expected auth_challenge, got {challenge_msg.get('type')!r}"
                return False
            challenge = challenge_msg.get("payload", {}).get("challenge")
            if not challenge:
                _last_failure = "server challenge was empty"
                return False
            token = make_auth_token(get_or_create_master_key(), challenge)
            await ws.send(json.dumps({
                "type": "auth_response",
                "payload": {"token": token},
            }))
            # A successful auth is followed by normal session traffic. We do
            # not need to consume the whole snapshot; receiving one frame is
            # enough to prove the authenticated connection reached the runtime.
            raw = await asyncio.wait_for(ws.recv(), timeout=3)
            msg = json.loads(raw)
            if msg.get("type") != "session_ready":
                _last_failure = f"expected session_ready, got {msg.get('type')!r}"
                return False
            return True
    except Exception as exc:
        _last_failure = f"{type(exc).__name__}: {str(exc)[:180]}"
        return False


async def _wait(port: int, timeout_s: int) -> bool:
    deadline = time.monotonic() + max(1, timeout_s)
    while time.monotonic() < deadline:
        remaining = max(0.1, deadline - time.monotonic())
        try:
            if await asyncio.wait_for(_check(port), timeout=min(4.0, remaining)):
                return True
        except asyncio.TimeoutError:
            pass
        await asyncio.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    return False


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8899
    timeout_s = int(sys.argv[2]) if len(sys.argv) > 2 else 30

    print(f"Waiting for authenticated SAM WebSocket on port {port}...")
    ok = asyncio.run(_wait(port, timeout_s))

    if ok:
        print(f"SAM backend is authenticated and ready on port {port}.")
        sys.exit(0)

    print()
    print(f"[ERROR] SAM backend did not become authenticated within {timeout_s} seconds.")
    print(f"Last handshake failure: {_last_failure}")
    print('Check the "SAM Backend" window for startup errors, missing dependencies,')
    print("or an unavailable LLM/model backend.")
    sys.exit(1)
