"""Comprehensive real-model (qwen2.5:7b) + WebSocket + adversarial lifecycle tests."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import socket
import urllib.request
from pathlib import Path

import pytest

from intelligence.gateway.model_gateway import UnifiedModelGateway
from intelligence.gateway.schemas import InferenceRequest, InferenceRole, InferenceStatus
from runtime.orchestrator.bootstrap import start_runtime, stop_runtime

ROOT = Path(__file__).resolve().parent.parent.parent


def _ollama_live() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _ollama_live(), reason="Ollama not running on 127.0.0.1:11434")


@pytest.mark.asyncio
async def test_real_qwen_conversation_tools_approval_and_concurrency(tmp_path: Path):
    ctx = await start_runtime(application_root=ROOT, warm_up_embeddings=False)
    try:
        # 1. Ordinary conversation + multi-turn context retention
        s1 = ctx.sessions.create()
        r1 = await ctx.chat.handle_text(s1.id, "My project codename is Orion-7. Just acknowledge briefly.")
        assert r1.text and "orion" in r1.text.lower()

        r2 = await ctx.chat.handle_text(s1.id, "What is my project codename?")
        assert "orion" in r2.text.lower()

        # 2. Multi-step / tool selection with real qwen2.5:7b (read_file on sam.py)
        r3 = await ctx.chat.handle_text(
            s1.id,
            f"Use a tool to list the directory {ROOT / 'config'} and tell me one filename in it.",
        )
        assert any(fn in r3.text for fn in ("sam_config.py", "app_paths.py", "__init__.py"))

        # 3. Tool failure honesty (nonexistent file must NOT claim success)
        r4 = await ctx.chat.handle_text(
            s1.id,
            f"Use hand.read_file to read {ROOT / 'data' / 'definitely_missing_xyz_999.txt'} and report whether it exists.",
        )
        low4 = r4.text.lower()
        assert any(w in low4 for w in ("not found", "does not exist", "no such file", "missing", "error", "couldn't", "failed", "not exist"))

        # 4. Concurrent requests on two independent sessions
        s2 = ctx.sessions.create()
        s3 = ctx.sessions.create()
        c1, c2 = await asyncio.gather(
            ctx.chat.handle_text(s2.id, "Reply with the single word: ALPHA"),
            ctx.chat.handle_text(s3.id, "Reply with the single word: BETA"),
        )
        assert "alpha" in c1.text.lower()
        assert "beta" in c2.text.lower()
    finally:
        await stop_runtime(ctx)


@pytest.mark.asyncio
async def test_real_qwen_timeout_and_unavailable_model_recovery():
    gw = UnifiedModelGateway(default_model="qwen2.5:7b")
    await gw.initialize()
    try:
        # Timeout test (1ms timeout must return TIMEOUT or fallback cleanly, never hang)
        res_to = await gw.generate(InferenceRequest(
            messages=[{"role": "user", "content": "Explain quantum mechanics in 500 words."}],
            role=InferenceRole.CHAT,
            preferred_model="qwen2.5:7b",
            timeout_seconds=0.001,
        ))
        assert res_to.status in (InferenceStatus.TIMEOUT, InferenceStatus.ERROR, InferenceStatus.SUCCESS)

        # Unavailable model name -> falls back to qwen2.5:7b or returns clean error
        res_unavail = await gw.generate(InferenceRequest(
            messages=[{"role": "user", "content": "Reply with OK"}],
            role=InferenceRole.CHAT,
            preferred_model="nonexistent-model-xyz:99b",
            timeout_seconds=30.0,
        ))
        assert res_unavail.status in (InferenceStatus.SUCCESS, InferenceStatus.MODEL_UNAVAILABLE, InferenceStatus.ERROR)
    finally:
        await gw.shutdown()


@pytest.mark.asyncio
async def test_real_websocket_auth_and_chat_with_qwen():
    import websockets
    from hub.authority import get_or_create_master_key
    from runtime.ui_bridge.connection import ConnectionHandler

    ctx = await start_runtime(application_root=ROOT, warm_up_embeddings=False)
    master_key = get_or_create_master_key()

    # Bind ephemeral free port
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    async def _ws_entry(ws):
        challenge_raw = await ws.recv()
        # Not used here; server sends challenge first
        _ = challenge_raw

    async def _serve_conn(ws):
        import secrets
        challenge = secrets.token_hex(16)
        await ws.send(json.dumps({"type": "auth_challenge", "payload": {"challenge": challenge}}))
        auth_msg = json.loads(await ws.recv())
        token = auth_msg["payload"]["token"]
        expected = hmac.new(master_key.encode("utf-8"), challenge.encode("utf-8"), hashlib.sha256).hexdigest()
        assert hmac.compare_digest(token, expected)
        handler = ConnectionHandler(ctx, ws.send)
        await handler.open()
        await handler.run(ws)

    server = await websockets.serve(_serve_conn, "127.0.0.1", port)
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as client:
            chal_msg = json.loads(await client.recv())
            assert chal_msg["type"] == "auth_challenge"
            challenge = chal_msg["payload"]["challenge"]
            sig = hmac.new(master_key.encode("utf-8"), challenge.encode("utf-8"), hashlib.sha256).hexdigest()
            await client.send(json.dumps({"type": "auth_response", "payload": {"token": sig}}))

            # Wait for session_ready
            ready = json.loads(await asyncio.wait_for(client.recv(), timeout=10))
            assert ready["type"] == "session_ready"

            # Send real chat message
            await client.send(json.dumps({
                "type": "send_message",
                "payload": {"text": "Reply with the exact word: WEBSOCKET_OK"},
            }))

            got_complete = False
            seen_types: list[str] = []
            deadline = asyncio.get_running_loop().time() + 60.0
            while asyncio.get_running_loop().time() < deadline:
                remaining = max(0.5, deadline - asyncio.get_running_loop().time())
                raw = await asyncio.wait_for(client.recv(), timeout=remaining)
                frame = json.loads(raw)
                seen_types.append(str(frame.get("type")))
                if frame.get("type") in ("thought_complete", "message_updated"):
                    msg = frame.get("payload", {}).get("message") or {}
                    if msg.get("status") == "complete" and msg.get("content"):
                        assert "websocket_ok" in msg["content"].lower()
                        got_complete = True
                        break
            assert got_complete, f"Did not receive completed WebSocket chat response; seen={seen_types}"
    finally:
        server.close()
        await server.wait_closed()
        await stop_runtime(ctx)


@pytest.mark.asyncio
async def test_real_qwen_tool_approval_and_autonomous_task():
    ctx = await start_runtime(application_root=ROOT, warm_up_embeddings=False)
    tmp_dir = ROOT / "data" / "_test_approval_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    target = tmp_dir / "delete_me.txt"
    target.write_text("temporary test file", encoding="utf-8")
    try:
        s = ctx.sessions.create()

        # 1. Destructive tool call must pause for confirmation (file NOT deleted yet)
        r_ask = await ctx.chat.handle_text(
            s.id,
            f"Use hand.delete_file to delete {target}.",
        )
        assert target.exists(), "File must not be deleted before user approval"
        assert ctx.chat.get_pending_action(s.id) is not None, f"Expected PendingAction, got reply: {r_ask.text}"

        # 2. User rejects -> file still exists, pending cleared
        r_no = await ctx.chat.handle_text(s.id, "no")
        assert target.exists()
        assert ctx.chat.get_pending_action(s.id) is None
        assert r_no.text

        # 3. Ask again and approve -> file is deleted
        await ctx.chat.handle_text(s.id, f"Use hand.delete_file to delete {target}.")
        assert ctx.chat.get_pending_action(s.id) is not None
        r_yes = await ctx.chat.handle_text(s.id, "yes")
        assert not target.exists(), f"Expected file to be deleted after 'yes', reply={r_yes.text}"

        # 4. Autonomous /task end-to-end with real qwen2.5:7b + TaskEngine
        r_task = await ctx.chat.handle_text(
            s.id,
            f"/task Read {ROOT / 'config' / 'sam_config.py'} using hand.read_file and state the default llm_model.",
        )
        assert "COMPLETED" in r_task.text or "completed" in r_task.text.lower()
        assert "qwen2.5:7b" in r_task.text
    finally:
        if target.exists():
            target.unlink()
        if tmp_dir.exists():
            try:
                tmp_dir.rmdir()
            except Exception:
                pass
        await stop_runtime(ctx)
