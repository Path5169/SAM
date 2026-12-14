"""Exercise one real model-driven filesystem action through SAM's WebSocket UI protocol."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import websockets

SAM_ROOT = Path(__file__).resolve().parents[1]
if str(SAM_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM_ROOT))

from hub.authority import get_or_create_master_key, make_auth_token


async def receive_until(ws, kinds: set[str], timeout: float = 120) -> dict:
    while True:
        message = json.loads(await asyncio.wait_for(ws.recv(), timeout))
        if message.get("type") in kinds:
            return message


async def main() -> int:
    request = (
        "Use your filesystem tools to create C:\\Users\\PARTH\\Desktop\\SAM_QA_STAGE2 "
        "and inside it create hello.txt containing exactly Hello SAM Stage 2. "
        "Verify the file after creating it, then report only the verified result."
    )
    async with websockets.connect("ws://127.0.0.1:8899", open_timeout=5, close_timeout=5) as ws:
        challenge = json.loads(await ws.recv())
        token = make_auth_token(get_or_create_master_key(), challenge["payload"]["challenge"])
        await ws.send(json.dumps({"type": "auth_response", "payload": {"token": token}}))
        await receive_until(ws, {"screen_status"}, 10)
        await ws.send(json.dumps({"type": "send_message", "payload": {"text": request}}))
        event = await receive_until(ws, {"thought_complete", "error"})
        first_text = ((event.get("payload") or {}).get("message") or {}).get("content", "")
        if "permission" in first_text.lower() and "hand.create_dir" in first_text:
            await ws.send(json.dumps({"type": "send_message", "payload": {"text": "YES"}}))
            event = await receive_until(ws, {"thought_complete", "error"})
        print(json.dumps(event, indent=2))
        return 0 if event.get("type") == "thought_complete" else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
