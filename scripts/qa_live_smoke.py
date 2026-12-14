"""Small real-client smoke test for an already running local SAM backend.

This intentionally speaks the same authenticated WebSocket protocol as the
desktop UI.  It is for local QA only and does not contact external services.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

import websockets

# Scripts executed by path receive scripts/ as sys.path[0], unlike sam.py.
# Add the repository root before importing SAM packages.
SAM_ROOT = Path(__file__).resolve().parents[1]
if str(SAM_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM_ROOT))

from hub.authority import get_or_create_master_key, make_auth_token


async def receive_until(ws, expected: set[str], timeout: float = 60.0) -> list[dict]:
    messages: list[dict] = []
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
        message = json.loads(raw)
        messages.append(message)
        if message.get("type") in expected:
            return messages


async def main() -> int:
    async with websockets.connect("ws://127.0.0.1:8899", open_timeout=5, close_timeout=5) as ws:
        challenge = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        if challenge.get("type") != "auth_challenge":
            raise RuntimeError(f"expected auth_challenge, got {challenge!r}")
        token = make_auth_token(get_or_create_master_key(), challenge["payload"]["challenge"])
        await ws.send(json.dumps({"type": "auth_response", "payload": {"token": token}}))
        initial = await receive_until(ws, {"screen_status"}, timeout=10)

        await ws.send(json.dumps({"type": "ping", "payload": {}}))
        await receive_until(ws, {"pong"}, timeout=5)
        await ws.send(json.dumps({"type": "get_health", "payload": {}}))
        health = (await receive_until(ws, {"health"}, timeout=5))[-1]
        await ws.send(json.dumps({"type": "get_chat_model", "payload": {}}))
        model = (await receive_until(ws, {"chat_model", "error"}, timeout=10))[-1]

        await ws.send(json.dumps({"type": "send_message", "payload": {"text": "Calculate 21 + 21. Reply with only the number."}}))
        response = (await receive_until(ws, {"thought_complete", "error"}, timeout=120))[-1]
        text = ((response.get("payload") or {}).get("message") or {}).get("content", "")
        result = {
            "initial_events": [item.get("type") for item in initial],
            "health": health,
            "model": model,
            "chat_response": text,
            "chat_exact": text.strip() == "42",
        }
        print(json.dumps(result, indent=2))
        return 0 if result["chat_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
