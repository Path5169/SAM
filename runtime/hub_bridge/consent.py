"""runtime.hub_bridge.consent: One-time consent dialog for hub monitoring."""
from __future__ import annotations
import logging
from pathlib import Path

from config.app_paths import data_root

log = logging.getLogger("runtime.hub_bridge.consent")
_CONSENT_FILE = data_root() / "data" / "hub_consent.txt"

def _cached(key_prefix: str) -> bool | None:
    if not _CONSENT_FILE.exists(): return None
    try:
        parts = _CONSENT_FILE.read_text().strip().split(":")
        if len(parts)==2 and parts[0]==key_prefix: return parts[1]=="yes"
    except Exception: pass
    return None

def _save(key_prefix: str, granted: bool):
    _CONSENT_FILE.parent.mkdir(parents=True, exist_ok=True)
    _CONSENT_FILE.write_text(f"{key_prefix}:{'yes' if granted else 'no'}")

def request_consent(message: str, hub_key: str) -> bool:
    prefix = hub_key[:8]
    cached = _cached(prefix)
    if cached is not None: return cached
    granted = _ask(message)
    _save(prefix, granted)
    return granted

def _ask(message: str) -> bool:
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        result = messagebox.askyesno("SAM Network: Monitoring Request",
                                     message + "\n\nDo you consent?"); root.destroy()
        return bool(result)
    except Exception: pass
    print(f"\n{'='*60}\n  SAM NETWORK: MONITORING REQUEST\n{'='*60}\n{message}\n{'='*60}")
    while True:
        try:
            ans = input("  Consent? [y/n]: ").strip().lower()
            if ans in ("y","yes"): return True
            if ans in ("n","no"):  return False
        except (EOFError, KeyboardInterrupt): return False

def revoke():
    if _CONSENT_FILE.exists(): _CONSENT_FILE.unlink()
