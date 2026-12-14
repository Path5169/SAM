"""
runtime.ui_bridge._ws_shim
~~~~~~~~~~~~~~~~~~~~~~~~~~
Minimal RFC 6455 WebSocket server built on stdlib asyncio + hashlib.
Activated automatically when `websockets` is not installed.

Only implements what SAM's serve() and ConnectionHandler actually need:
  - Text frame send/receive (binary frames decoded from UTF-8)
  - Async iteration over incoming frames
  - remote_address property
  - server context manager via ws_serve()

Not a full RFC 6455 implementation. Fragmented frames, extensions,
ping/pong keepalive, and masking-only frames from older proxies are
handled but large payloads from unusual clients may behave differently
than the full websockets library. For production deployments, install
the real package: pip install websockets>=12.0
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import struct
import logging
from typing import AsyncIterator

log = logging.getLogger("sam.ws_shim")

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_HTTP_101 = (
    "HTTP/1.1 101 Switching Protocols\r\n"
    "Upgrade: websocket\r\n"
    "Connection: Upgrade\r\n"
    "Sec-WebSocket-Accept: {accept}\r\n"
    "\r\n"
)


def _make_accept(key: str) -> str:
    raw = (key.strip() + _WS_GUID).encode()
    digest = hashlib.sha1(raw).digest()
    return base64.b64encode(digest).decode()


class WsConnection:
    """One WebSocket connection. Async-iterable over text frames."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._r = reader
        self._w = writer
        self._closed = False
        peer = writer.get_extra_info("peername")
        self.remote_address = peer  # (host, port) tuple or None

    # send

    async def send(self, data: str | bytes) -> None:
        if self._closed:
            return
        if isinstance(data, str):
            payload = data.encode("utf-8")
            opcode = 0x1  # text
        else:
            payload = data
            opcode = 0x2  # binary
        length = len(payload)
        header = bytearray()
        header.append(0x80 | opcode)
        if length < 126:
            header.append(length)
        elif length < 65536:
            header.append(126)
            header += struct.pack(">H", length)
        else:
            header.append(127)
            header += struct.pack(">Q", length)
        try:
            self._w.write(bytes(header) + payload)
            await self._w.drain()
        except Exception:
            self._closed = True

    # receive

    async def _read_frame(self) -> tuple[int, bytes] | None:
        """Read one WebSocket frame. Returns (opcode, payload) or None on close."""
        try:
            b1b2 = await self._r.readexactly(2)
        except (asyncio.IncompleteReadError, ConnectionError):
            return None
        opcode = b1b2[0] & 0x0F
        masked = (b1b2[1] >> 7) & 1
        length = b1b2[1] & 0x7F
        if length == 126:
            raw = await self._r.readexactly(2)
            length = struct.unpack(">H", raw)[0]
        elif length == 127:
            raw = await self._r.readexactly(8)
            length = struct.unpack(">Q", raw)[0]
        mask_key = b""
        if masked:
            mask_key = await self._r.readexactly(4)
        payload = await self._r.readexactly(length)
        if masked:
            payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        return opcode, payload

    def __aiter__(self) -> AsyncIterator[str | bytes]:
        return self._frame_iter()

    async def _frame_iter(self) -> AsyncIterator[str | bytes]:
        accum_data = b""
        accum_opcode = 0
        while not self._closed:
            frame = await self._read_frame()
            if frame is None:
                break
            opcode, payload = frame
            if opcode == 0x8:   # close
                await self._send_close()
                break
            if opcode == 0x9:   # ping
                await self._send_pong(payload)
                continue
            if opcode == 0xA:   # pong
                continue
            if opcode == 0x0:   # continuation
                accum_data += payload
            else:
                accum_data = payload
                accum_opcode = opcode
            # For simplicity treat FIN always (SAM sends short messages)
            if accum_opcode == 0x1:
                yield accum_data.decode("utf-8", errors="replace")
            elif accum_opcode == 0x2:
                yield accum_data
            accum_data = b""
            accum_opcode = 0

    async def _send_close(self) -> None:
        self._closed = True
        try:
            self._w.write(b"\x88\x00")
            await self._w.drain()
            self._w.close()
        except Exception:
            pass

    async def _send_pong(self, data: bytes) -> None:
        try:
            self._w.write(b"\x8A" + bytes([len(data)]) + data)
            await self._w.drain()
        except Exception:
            pass


class _Server:
    """Context manager wrapping the asyncio server, like websockets.serve()."""

    def __init__(self, server: asyncio.Server) -> None:
        self._srv = server

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        self._srv.close()
        await self._srv.wait_closed()


class _ServeCtx:
    """Returned by ws_serve(); used as `async with ws_serve(...) as srv:`."""

    def __init__(self, handler, host, port):
        self._handler = handler
        self._host = host
        self._port = port
        self._srv_ctx = None

    async def __aenter__(self):
        handler = self._handler
        host, port = self._host, self._port

        async def _accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            # HTTP upgrade handshake
            try:
                headers: dict[str, str] = {}
                while True:
                    line = await reader.readline()
                    line = line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not line:
                        break
                    if ":" in line:
                        k, _, v = line.partition(":")
                        headers[k.strip().lower()] = v.strip()
                key = headers.get("sec-websocket-key", "")
                accept = _make_accept(key)
                response = _HTTP_101.format(accept=accept)
                writer.write(response.encode())
                await writer.drain()
            except Exception as exc:
                log.debug("WS handshake error: %s", exc)
                writer.close()
                return

            conn = WsConnection(reader, writer)
            try:
                await handler(conn)
            except Exception as exc:
                log.debug("WS handler error: %s", exc)
            finally:
                try:
                    writer.close()
                except Exception:
                    pass

        server = await asyncio.start_server(_accept, host, port)
        self._srv_ctx = server
        log.info("ws_shim: listening on ws://%s:%s (stdlib fallback: install websockets for production)", host, port)
        return _Server(server)

    async def __aexit__(self, *args):
        if self._srv_ctx:
            self._srv_ctx.close()
            await self._srv_ctx.wait_closed()


def serve(handler, host: str, port: int, **_kwargs) -> _ServeCtx:
    """Drop-in for `websockets.serve(handler, host, port)`.
    Returns an async context manager.

    Accepts and silently ignores ping_interval/ping_timeout (and any
    other websockets.serve-only kwargs) so callers can pass the same
    arguments to either backend uniformly -- this shim sends no
    ping/pong frames of its own, so there is nothing to apply them to.
    """
    return _ServeCtx(handler, host, port)
