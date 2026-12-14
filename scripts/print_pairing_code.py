#!/usr/bin/env python3
"""scripts/print_pairing_code.py: generate the QR pairing code for the
Android companion app.

Run this on the laptop (the hub). It mints a fresh per-device key
(hub/authority.py's `issue_device_key`, stored in
data/paired_devices.json) and prints a JSON payload containing the hub's
WebSocket URL, that device's id, and that device's key. Scan the printed QR
with the SAM Companion app's "Pair with QR code" screen and you're done; no
manual key-copying.

Each run of this script pairs one new device with its own key, so a
lost/stolen phone can later be individually revoked with
scripts/manage_devices.py revoke <device_id>: without invalidating any
other paired device or the hub's own identity. (Older clients paired before
this existed still authenticate via the single shared master key in
hub/authority.py's `get_or_create_master_key`; that fallback path has no
per-device revocation, which is exactly the gap per-device keys close.)

Usage:
    python scripts/print_pairing_code.py --host 100.101.102.103
    python scripts/print_pairing_code.py --host 100.101.102.103 --port 8899
    python scripts/print_pairing_code.py --host 100.101.102.103 --device-name "Sam's Pixel"

--host should be your laptop's Tailscale IP (run `tailscale ip -4` on the
laptop to find it) if you want the phone to reach this from anywhere, not
just the same LAN -- see docs/architecture/AUTONOMY.md's networking notes.
This script does not detect that IP for you: guessing wrong here means
generating a QR code that looks fine but doesn't work, so it's safer to
require it explicitly than to silently pick a LAN-only address.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SAM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SAM_ROOT))

from hub.authority import issue_device_key


def render_ascii_qr(data: str) -> str | None:
    """Best-effort terminal QR code. Returns None (not an error) if the
    optional `qrcode` package isn't installed -- pairing still works via
    the printed JSON, just without a scan-friendly code."""
    try:
        import qrcode
        import qrcode.image.pure  # noqa: F401 -- confirms extras aren't required
    except ImportError:
        return None

    qr = qrcode.QRCode(border=1)
    qr.add_data(data)
    qr.make(fit=True)
    import io
    buf = io.StringIO()
    qr.print_ascii(out=buf, tty=False)
    return buf.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", required=True, help="hub's reachable IP (Tailscale IP recommended)")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--device-name", default="hub", help="label shown in the app's connection status")
    args = parser.parse_args()

    device_id, key = issue_device_key(args.device_name)
    payload = {
        "hub_url": f"ws://{args.host}:{args.port}",
        "device_id": device_id,
        "key": key,
        "device_name": args.device_name,
    }
    data = json.dumps(payload)

    print(f"Hub URL   : {payload['hub_url']}")
    print(f"Device ID : {device_id}  (use this with scripts/manage_devices.py to revoke later)")
    print(f"Key       : {key[:8]}...{key[-4:]} (64 hex chars total, not printed in full to keep it off your")
    print("            terminal scrollback -- the QR code below still carries the real value)")
    print()

    ascii_qr = render_ascii_qr(data)
    if ascii_qr:
        print(ascii_qr)
        print("Scan this with SAM Companion's 'Pair with QR code' screen.")
    else:
        print("Install the optional 'qrcode' package for a scannable code:")
        print("    pip install qrcode --break-system-packages")
        print()
        print("Until then, paste this JSON into the app's manual-entry pairing field:")
        print(data)

    return 0


if __name__ == "__main__":
    sys.exit(main())
