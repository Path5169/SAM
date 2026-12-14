"""Test driver: send one message to a running SAM backend exactly like the UI does.

Usage: python sam_chat.py <out_name> [--timeout N] [--yes] "message text"
Writes every received event to test_results/<out_name>.events.jsonl and a
summary to test_results/<out_name>.out (final reply + event-type timeline).
--yes answers a permission prompt with YES (only used when explicitly passed).
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import websockets

HERE = Path(__file__).resolve().parent
SAM_ROOT = HERE.parent
sys.path.insert(0, str(SAM_ROOT))
from hub.authority import get_or_create_master_key, make_auth_token  # noqa: E402


async def run(name: str, text: str, timeout: float, auto_yes: bool) -> int:
    events_path = HERE / f"{name}.events.jsonl"
    out_path = HERE / f"{name}.out"
    timeline: list[str] = []
    final = ""
    status = "NO_TERMINAL_EVENT"
    start = time.time()
    with events_path.open("w", encoding="utf-8") as ev_file:
        try:
            async with websockets.connect("ws://127.0.0.1:8899", open_timeout=10, close_timeout=5) as ws:
                challenge = json.loads(await asyncio.wait_for(ws.recv(), 10))
                token = make_auth_token(get_or_create_master_key(), challenge["payload"]["challenge"])
                await ws.send(json.dumps({"type": "auth_response", "payload": {"token": token}}))
                await ws.send(json.dumps({"type": "send_message", "payload": {"text": text}}))
                sent_yes = 0
                while time.time() - start < timeout:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), 5)
                    except asyncio.TimeoutError:
                        continue
                    msg = json.loads(raw)
                    ev_file.write(json.dumps({"t": round(time.time() - start, 2), **msg}) + "\n")
                    ev_file.flush()
                    kind = msg.get("type")
                    timeline.append(f"{time.time() - start:6.1f}s {kind}")
                    if kind in ("thought_complete", "error"):
                        content = ((msg.get("payload") or {}).get("message") or {}).get("content") or json.dumps(msg.get("payload"))
                        final = content
                        if (auto_yes and sent_yes < 5 and "permission" in content.lower()):
                            sent_yes += 1
                            await ws.send(json.dumps({"type": "send_message", "payload": {"text": "YES"}}))
                            continue
                        status = kind
                        break
                else:
                    status = "TIMEOUT"
        except Exception as exc:  # noqa: BLE001
            status = f"DRIVER_EXC {type(exc).__name__}: {exc}"
    out_path.write_text(
        f"STATUS: {status}\nELAPSED: {time.time() - start:.1f}s\nREQUEST: {text}\n\nFINAL REPLY:\n{final}\n\nTIMELINE:\n"
        + "\n".join(timeline[-80:]),
        encoding="utf-8",
    )
    return 0 if status == "thought_complete" else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    name = args.pop(0)
    timeout = 180.0
    auto_yes = False
    while args and args[0].startswith("--"):
        flag = args.pop(0)
        if flag == "--timeout":
            timeout = float(args.pop(0))
        elif flag == "--yes":
            auto_yes = True
    raise SystemExit(asyncio.run(run(name, " ".join(args), timeout, auto_yes)))
