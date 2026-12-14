"""Windows interactive desktop session probe.

Accurately determines whether an unlocked interactive user desktop is
available (as opposed to Session 0, locked workstation, or headless host).
SAM never claims to perform GUI automation when interactive_available is False.
"""
from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SessionProbeResult:
    interactive_available: bool
    session_locked: bool
    session_id: int | None
    reason: str
    platform: str

    def to_dict(self) -> dict:
        return asdict(self)


def probe_interactive_session() -> SessionProbeResult:
    """Probe whether the current process has access to an unlocked interactive desktop."""
    sys_name = platform.system()
    if sys_name != "Windows":
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        return SessionProbeResult(
            interactive_available=has_display,
            session_locked=False,
            session_id=None,
            reason="display_present" if has_display else "no_display_env",
            platform=sys_name,
        )

    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32

        pid = kernel32.GetCurrentProcessId()
        session_id_val = ctypes.c_ulong(0)
        session_id: int | None = None
        if kernel32.ProcessIdToSessionId(pid, ctypes.byref(session_id_val)):
            session_id = int(session_id_val.value)

        if session_id == 0:
            return SessionProbeResult(
                interactive_available=False,
                session_locked=True,
                session_id=0,
                reason="running_in_session_0",
                platform=sys_name,
            )

        # OpenInputDesktop fails (returns NULL) when the workstation is locked
        # or when running on a non-interactive WindowStation.
        DESKTOP_SWITCHDESKTOP = 0x0100
        hdesk = user32.OpenInputDesktop(0, False, DESKTOP_SWITCHDESKTOP)
        if not hdesk:
            return SessionProbeResult(
                interactive_available=False,
                session_locked=True,
                session_id=session_id,
                reason="desktop_locked_or_non_interactive",
                platform=sys_name,
            )

        try:
            # Verify desktop name is "Default" (not "Winlogon" or "Screen-saver").
            UOI_NAME = 2
            buf = ctypes.create_unicode_buffer(256)
            needed = ctypes.c_ulong(0)
            ok = user32.GetUserObjectInformationW(hdesk, UOI_NAME, buf, ctypes.sizeof(buf), ctypes.byref(needed))
            desk_name = buf.value if ok else ""
        finally:
            user32.CloseDesktop(hdesk)

        if desk_name and desk_name.lower() != "default":
            return SessionProbeResult(
                interactive_available=False,
                session_locked=True,
                session_id=session_id,
                reason=f"non_default_desktop:{desk_name}",
                platform=sys_name,
            )

        return SessionProbeResult(
            interactive_available=True,
            session_locked=False,
            session_id=session_id,
            reason="interactive_desktop_unlocked",
            platform=sys_name,
        )
    except Exception as exc:
        return SessionProbeResult(
            interactive_available=False,
            session_locked=True,
            session_id=None,
            reason=f"probe_error:{exc.__class__.__name__}",
            platform=sys_name,
        )
