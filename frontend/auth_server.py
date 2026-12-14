"""Tiny localhost-only auth bridge for the browser frontend.

Runs alongside the SAM backend. Computes HMAC tokens so the master key
never reaches browser JavaScript.

Usage:  python frontend/auth_server.py
"""
from __future__ import annotations

import json
import sys
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

# Add SAM root to sys.path so hub.authority resolves
_SAM_ROOT = Path(__file__).resolve().parent.parent
if str(_SAM_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAM_ROOT))

from hub.authority import get_or_create_master_key, make_auth_token

_master_key: str | None = None


def _get_key() -> str:
    global _master_key
    if _master_key is None:
        _master_key = get_or_create_master_key()
    return _master_key


class AuthHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # silence default request logging

    def _cors_headers(self):
        # Vite is deliberately bound to 127.0.0.1 by the SAM launcher; keep
        # CORS loopback-only while allowing either conventional local origin.
        origin = self.headers.get("Origin", "")
        if origin in {"http://127.0.0.1:5173", "http://localhost:5173"}:
            self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors_headers()
        self.end_headers()

    def do_POST(self):
        if self.path != "/api/auth-token":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length else {}
        challenge = body.get("challenge", "")
        if not challenge:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({"error": "missing challenge"}).encode())
            return
        token = make_auth_token(_get_key(), challenge)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps({"token": token}).encode())


if __name__ == "__main__":
    port = 3001
    server = HTTPServer(("127.0.0.1", port), AuthHandler)
    print(f"[auth-bridge] listening on http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[auth-bridge] stopped")
