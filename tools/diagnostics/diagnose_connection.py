"""
tools/diagnostics/diagnose_connection.py
=======================
Standalone diagnostic: no Flet, no SAM imports. Just tries to connect
to the SAM backend exactly the way tools/ui/debug_ui.py does, and prints
verbose, step-by-step output so we can see exactly where/why it fails.

This version explicitly tests 127.0.0.1 (IPv4) and ::1 (IPv6)
SEPARATELY, because on some Windows machines "localhost" resolves to
::1 first and something on the network stack (VPN software, Hyper-V
virtual switches, some endpoint security tools) can intercept or
mishandle IPv6 loopback traffic while IPv4 loopback works fine.

Run this WHILE the SAM backend window is open and showing
"listening on ws://0.0.0.0:8899".

Usage:  python tools/diagnostics/diagnose_connection.py
"""
import asyncio
import socket
import sys

PORT = 8899  # matches config/sam_config.py's SAM_PORT default
TARGETS = [
    ("127.0.0.1 (IPv4)", "127.0.0.1"),
    ("::1 (IPv6)", "::1"),
    ("localhost (however it resolves)", "localhost"),
]


def check_raw_tcp(host):
    print(f"    [a] Raw TCP connect to {host}:{PORT} ...")
    try:
        s = socket.create_connection((host, PORT), timeout=3)
        print("        OK - TCP connection succeeded.")
        s.close()
        return True
    except Exception as exc:
        print(f"        FAILED: {type(exc).__name__}: {exc}")
        return False


def check_raw_handshake(host):
    print(f"    [b] Raw HTTP upgrade handshake to {host}:{PORT} ...")
    try:
        s = socket.create_connection((host, PORT), timeout=3)
        req = (
            "GET / HTTP/1.1\r\n"
            f"Host: {host}:{PORT}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        s.sendall(req.encode())
        s.settimeout(3)
        data = s.recv(4096)
        print(f"        Raw response bytes ({len(data)} bytes): {data!r}")
        s.close()
        if data.startswith(b"HTTP/1.1 101"):
            print("        OK - valid WebSocket upgrade response.")
        elif not data:
            print("        FAILED - connection closed with ZERO bytes back.")
        else:
            print("        UNEXPECTED - got bytes back but not a 101 response.")
        return data
    except Exception as exc:
        print(f"        FAILED: {type(exc).__name__}: {exc}")
        return None


def check_which_python():
    print(f"[0] Python executable: {sys.executable}")
    print(f"    Python version:    {sys.version}")
    try:
        import websockets
        print(f"    websockets found at: {websockets.__file__}  (version {getattr(websockets,'__version__','?')})")
    except ImportError:
        print("    websockets: NOT INSTALLED for this interpreter")
    try:
        import flet
        print(f"    flet found at: {flet.__file__}  (version {getattr(flet,'__version__','?')})")
    except ImportError:
        print("    flet: NOT INSTALLED for this interpreter")


async def check_websockets_library(url):
    print(f"    [c] websockets.connect({url!r}) ...")
    try:
        import websockets
    except ImportError:
        print("        websockets package is NOT installed. Run:  pip install websockets")
        return
    try:
        ws = await asyncio.wait_for(websockets.connect(url), timeout=5)
        print("        OK - websockets.connect() succeeded.")
        await ws.close()
    except Exception as exc:
        print(f"        FAILED: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    print("=" * 60)
    print("SAM connection diagnostic (IPv4 vs IPv6 comparison)")
    print("=" * 60)
    check_which_python()
    print()

    for label, host in TARGETS:
        print(f"[{label}]")
        ok = check_raw_tcp(host)
        if ok:
            check_raw_handshake(host)
        url = f"ws://[{host}]:{PORT}" if ":" in host and host != "localhost" else f"ws://{host}:{PORT}"
        asyncio.run(check_websockets_library(url))
        print()

    print("=" * 60)
    print("Compare the three sections above. If 127.0.0.1 succeeds")
    print("but ::1 fails (or hangs), that confirms an IPv6 loopback")
    print("problem on this machine, unrelated to SAM's own code.")
    print("Copy everything above and send it back.")
    print("=" * 60)

