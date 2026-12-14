"""Authenticated local loopback IPC between Background Runtime and Interactive Session Agent.

Uses HMAC-SHA256 challenge-response over 127.0.0.1 TCP (default port 8901,
override via SAM_SESSION_AGENT_PORT) with a key derived from hub.authority's
persistent master key so no unauthenticated local process can invoke desktop
automation or screen capture.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
from typing import Any, Awaitable, Callable

from hub.authority import get_or_create_master_key

logger = logging.getLogger("sam.session_agent.ipc")

DEFAULT_IPC_HOST = "127.0.0.1"
DEFAULT_IPC_PORT = int(os.environ.get("SAM_SESSION_AGENT_PORT", "8901"))
IPC_TIMEOUT_S = 10.0

ActionHandler = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


def _derive_ipc_key(master_key: str) -> str:
    return hmac.new(master_key.encode("utf-8"), b"sam-session-agent-ipc-v1", hashlib.sha256).hexdigest()


def _sign_challenge(ipc_key: str, challenge: str) -> str:
    return hmac.new(ipc_key.encode("utf-8"), challenge.encode("utf-8"), hashlib.sha256).hexdigest()


class SessionAgentServer:
    """Loopback-only authenticated JSON-line IPC server running in the user's desktop session."""

    def __init__(
        self,
        handler: ActionHandler,
        *,
        host: str = DEFAULT_IPC_HOST,
        port: int = DEFAULT_IPC_PORT,
        master_key: str | None = None,
    ) -> None:
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError(f"SessionAgentServer must bind to loopback only, got {host!r}")
        self._handler = handler
        self._host = host
        self._port = port
        self._ipc_key = _derive_ipc_key(master_key or get_or_create_master_key())
        self._server: asyncio.AbstractServer | None = None

    @property
    def port(self) -> int:
        if self._server and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self._port

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self._host, self._port)
        logger.info("SessionAgentServer listening on %s:%d", self._host, self.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            challenge = secrets.token_hex(16)
            writer.write((json.dumps({"type": "ipc_challenge", "challenge": challenge}) + "\n").encode("utf-8"))
            await writer.drain()

            raw_auth = await asyncio.wait_for(reader.readline(), timeout=IPC_TIMEOUT_S)
            if not raw_auth:
                return
            auth_msg = json.loads(raw_auth.decode("utf-8"))
            token = str(auth_msg.get("token", ""))
            expected = _sign_challenge(self._ipc_key, challenge)
            if auth_msg.get("type") != "ipc_auth" or not hmac.compare_digest(expected, token):
                writer.write((json.dumps({"ok": False, "error": "unauthorized"}) + "\n").encode("utf-8"))
                await writer.drain()
                return

            writer.write((json.dumps({"type": "ipc_ready", "ok": True}) + "\n").encode("utf-8"))
            await writer.drain()

            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    req = json.loads(line.decode("utf-8"))
                    action = str(req.get("action", "")).strip()
                    params = req.get("params") if isinstance(req.get("params"), dict) else {}
                    if not action:
                        resp = {"ok": False, "error": "missing_action"}
                    else:
                        resp = await self._handler(action, params)
                except Exception as exc:
                    resp = {"ok": False, "error": "handler_error", "detail": str(exc)}
                writer.write((json.dumps(resp) + "\n").encode("utf-8"))
                await writer.drain()
        except Exception as exc:
            logger.debug("SessionAgentServer client error: %r", exc)
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


class SessionAgentClient:
    """Client used by the Background Runtime to talk to the Interactive Session Agent."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_IPC_HOST,
        port: int = DEFAULT_IPC_PORT,
        master_key: str | None = None,
        timeout: float = IPC_TIMEOUT_S,
    ) -> None:
        self._host = host
        self._port = port
        self._ipc_key = _derive_ipc_key(master_key or get_or_create_master_key())
        self._timeout = timeout

    async def call(self, action: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one authenticated IPC call. Never raises on connection failure;
        returns structured unavailable status so SAM never fabricates GUI actions.
        """
        writer: asyncio.StreamWriter | None = None
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(self._host, self._port),
                timeout=min(self._timeout, 3.0),
            )
            raw_chal = await asyncio.wait_for(reader.readline(), timeout=self._timeout)
            chal_msg = json.loads(raw_chal.decode("utf-8"))
            challenge = str(chal_msg.get("challenge", ""))
            if chal_msg.get("type") != "ipc_challenge" or not challenge:
                return {"ok": False, "error": "invalid_ipc_challenge"}

            token = _sign_challenge(self._ipc_key, challenge)
            writer.write((json.dumps({"type": "ipc_auth", "token": token}) + "\n").encode("utf-8"))
            await writer.drain()

            raw_ready = await asyncio.wait_for(reader.readline(), timeout=self._timeout)
            ready_msg = json.loads(raw_ready.decode("utf-8"))
            if not ready_msg.get("ok"):
                return {"ok": False, "error": ready_msg.get("error", "ipc_auth_failed")}

            req = {"action": action, "params": params or {}}
            writer.write((json.dumps(req) + "\n").encode("utf-8"))
            await writer.drain()

            raw_resp = await asyncio.wait_for(reader.readline(), timeout=self._timeout)
            if not raw_resp:
                return {"ok": False, "error": "ipc_eof"}
            return json.loads(raw_resp.decode("utf-8"))
        except (ConnectionRefusedError, TimeoutError, asyncio.TimeoutError, OSError) as exc:
            return {
                "ok": False,
                "error": "session_agent_unavailable",
                "detail": str(exc),
                "interactive_available": False,
            }
        except Exception as exc:
            return {"ok": False, "error": "ipc_error", "detail": str(exc)}
        finally:
            if writer is not None:
                try:
                    writer.close()
                    await writer.wait_closed()
                except Exception:
                    pass
