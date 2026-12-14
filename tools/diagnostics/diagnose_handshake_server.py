"""
tools/diagnostics/diagnose_handshake_server.py
=============================
A minimal, standalone WebSocket server (no SAM imports at all) that
prints every step of the HTTP upgrade handshake as it happens. Run
this INSTEAD of `python sam.py --headless`, then run
`tools/diagnostics/diagnose_connection.py` (or just start `tools/ui/debug_ui.py`) against it
and watch what prints here.

This isolates the problem to just the raw accept/handshake loop --
if this minimal server also shows 0 bytes going back, the cause is
environmental (antivirus/firewall/another process on the port), not
a bug in SAM's own handshake code.

Usage:  python tools/diagnostics/diagnose_handshake_server.py
Then, in another terminal in the same folder:  python tools/diagnostics/diagnose_connection.py
"""
import asyncio
import base64
import hashlib

HOST = "0.0.0.0"
PORT = 8899  # matches config/sam_config.py's SAM_PORT default
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _make_accept(key: str) -> str:
    raw = (key.strip() + _WS_GUID).encode()
    digest = hashlib.sha1(raw).digest()
    return base64.b64encode(digest).decode()


async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    peer = writer.get_extra_info("peername")
    print(f"[server] connection accepted from {peer}", flush=True)

    try:
        headers = {}
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=5)
            print(f"[server] readline() -> {line!r}", flush=True)
            if line == b"":
                print("[server] EOF reached before blank line -- client closed early", flush=True)
                writer.close()
                return
            decoded = line.decode("utf-8", errors="replace").rstrip("\r\n")
            if decoded == "":
                print("[server] blank line -- end of headers", flush=True)
                break
            if ":" in decoded:
                k, _, v = decoded.partition(":")
                headers[k.strip().lower()] = v.strip()

        print(f"[server] parsed headers: {headers}", flush=True)

        key = headers.get("sec-websocket-key", "")
        if not key:
            print("[server] WARNING: no Sec-WebSocket-Key header found!", flush=True)

        accept = _make_accept(key)
        response = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        )
        print(f"[server] about to write response:\n{response!r}", flush=True)
        writer.write(response.encode())
        await writer.drain()
        print("[server] response written + drained successfully", flush=True)

    except asyncio.TimeoutError:
        print("[server] TIMEOUT waiting for a header line from client", flush=True)
    except Exception as exc:
        print(f"[server] EXCEPTION during handshake: {type(exc).__name__}: {exc}", flush=True)
        import traceback
        traceback.print_exc()
    finally:
        try:
            writer.close()
        except Exception:
            pass
        print("[server] connection closed\n", flush=True)


async def main():
    server = await asyncio.start_server(handle, HOST, PORT)
    print(f"[server] listening on {HOST}:{PORT}", flush=True)
    print("[server] leave this window open, then run tools/diagnostics/diagnose_connection.py", flush=True)
    print("[server] or start tools/ui/debug_ui.py in another terminal\n", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[server] stopped.")
