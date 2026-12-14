#!/usr/bin/env python3
"""scripts/manage_devices.py: list, revoke, and re-enable individually
paired devices (phones, etc.) without touching the hub's own master key or
any other device's key.

This closes the gap the shared master key had: previously the only way to
"un-pair" a lost/stolen phone was to delete data/hub_master.key, which
un-pairs *every* device (and the hub itself) at once. Per-device keys are
issued by scripts/print_pairing_code.py and stored in
data/paired_devices.json (hub/authority.py); this script manages that file.

Usage:
    python scripts/manage_devices.py list
    python scripts/manage_devices.py revoke <device_id>
    python scripts/manage_devices.py unrevoke <device_id>

Revoking takes effect immediately for new connection attempts. It does not
forcibly disconnect a device that is already connected with a live session
-- restart the hub, or wait for that device's own reconnect cycle, if you
need it cut off instantly.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

SAM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SAM_ROOT))

from hub.authority import list_devices, revoke_device, unrevoke_device


def _fmt_time(ts: float | None) -> str:
    if ts is None:
        return "-"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def cmd_list(_args: argparse.Namespace) -> int:
    devices = list_devices()
    if not devices:
        print("No paired devices yet (data/paired_devices.json is empty or missing).")
        print("Devices are added by scripts/print_pairing_code.py when a phone is paired.")
        return 0
    for d in devices:
        status = "REVOKED" if d.get("revoked") else "active"
        print(f"{d['device_id']}  [{status:8}]  {d.get('nickname','?'):20}  "
              f"paired {_fmt_time(d.get('paired_at'))}"
              + (f"  revoked {_fmt_time(d.get('revoked_at'))}" if d.get("revoked") else ""))
    return 0


def cmd_revoke(args: argparse.Namespace) -> int:
    if revoke_device(args.device_id):
        print(f"Revoked {args.device_id}. It can no longer authenticate to this hub.")
        return 0
    print(f"No such device_id: {args.device_id}", file=sys.stderr)
    return 1


def cmd_unrevoke(args: argparse.Namespace) -> int:
    if unrevoke_device(args.device_id):
        print(f"Un-revoked {args.device_id}. It can authenticate again.")
        return 0
    print(f"No such device_id: {args.device_id}", file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="show all paired devices and their status").set_defaults(func=cmd_list)

    p_revoke = sub.add_parser("revoke", help="revoke a single device by its device_id")
    p_revoke.add_argument("device_id")
    p_revoke.set_defaults(func=cmd_revoke)

    p_unrevoke = sub.add_parser("unrevoke", help="re-enable a previously revoked device")
    p_unrevoke.add_argument("device_id")
    p_unrevoke.set_defaults(func=cmd_unrevoke)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
