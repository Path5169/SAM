"""Windows Core Audio device discovery/control and native Toast Notifications."""
from __future__ import annotations

import base64
import ctypes
import subprocess
import time
import xml.sax.saxutils as saxutils
from typing import Any

from .models import WindowsActionResult, audit_windows_action

# Core Audio COM GUIDs
_CLSID_MMDEVICE_ENUMERATOR = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
_IID_IMMDEVICE_ENUMERATOR = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
_IID_IAUDIO_ENDPOINT_VOLUME = "{5CDF2C82-841E-4546-9722-0CF74078229A}"


def _core_audio_endpoint():
    """Return (comtypes_initialized, endpoint_volume_iface) or (False, None)."""
    try:
        import comtypes  # type: ignore
        from comtypes import CLSCTX_ALL, GUID, COMMETHOD, HRESULT, IUnknown  # type: ignore
        from ctypes import POINTER, c_float, c_int, c_uint, c_void_p  # type: ignore

        comtypes.CoInitialize()

        class IAudioEndpointVolume(IUnknown):
            _iid_ = GUID(_IID_IAUDIO_ENDPOINT_VOLUME)
            _methods_ = [
                COMMETHOD([], HRESULT, "RegisterControlChangeNotify", (["in"], c_void_p, "pNotify")),
                COMMETHOD([], HRESULT, "UnregisterControlChangeNotify", (["in"], c_void_p, "pNotify")),
                COMMETHOD([], HRESULT, "GetChannelCount", (["out"], POINTER(c_uint), "pnChannelCount")),
                COMMETHOD([], HRESULT, "SetMasterVolumeLevel", (["in"], c_float, "fLevelDB"), (["in"], POINTER(GUID), "pguidEventContext")),
                COMMETHOD([], HRESULT, "SetMasterVolumeLevelScalar", (["in"], c_float, "fLevel"), (["in"], POINTER(GUID), "pguidEventContext")),
                COMMETHOD([], HRESULT, "GetMasterVolumeLevel", (["out"], POINTER(c_float), "pfLevelDB")),
                COMMETHOD([], HRESULT, "GetMasterVolumeLevelScalar", (["out"], POINTER(c_float), "pfLevel")),
                COMMETHOD([], HRESULT, "SetChannelVolumeLevel", (["in"], c_uint, "nChannel"), (["in"], c_float, "fLevelDB"), (["in"], POINTER(GUID), "pguidEventContext")),
                COMMETHOD([], HRESULT, "SetChannelVolumeLevelScalar", (["in"], c_uint, "nChannel"), (["in"], c_float, "fLevel"), (["in"], POINTER(GUID), "pguidEventContext")),
                COMMETHOD([], HRESULT, "GetChannelVolumeLevel", (["in"], c_uint, "nChannel"), (["out"], POINTER(c_float), "pfLevelDB")),
                COMMETHOD([], HRESULT, "GetChannelVolumeLevelScalar", (["in"], c_uint, "nChannel"), (["out"], POINTER(c_float), "pfLevel")),
                COMMETHOD([], HRESULT, "SetMute", (["in"], c_int, "bMute"), (["in"], POINTER(GUID), "pguidEventContext")),
                COMMETHOD([], HRESULT, "GetMute", (["out"], POINTER(c_int), "pbMute")),
            ]

        class IMMDevice(IUnknown):
            _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
            _methods_ = [
                COMMETHOD([], HRESULT, "Activate",
                          (["in"], POINTER(GUID), "iid"),
                          (["in"], c_uint, "dwClsCtx"),
                          (["in"], c_void_p, "pActivationParams"),
                          (["out"], POINTER(POINTER(IUnknown)), "ppInterface")),
                COMMETHOD([], HRESULT, "OpenPropertyStore", (["in"], c_uint, "stgmAccess"), (["out"], POINTER(c_void_p), "ppProperties")),
                COMMETHOD([], HRESULT, "GetId", (["out"], POINTER(ctypes.c_wchar_p), "ppstrId")),
                COMMETHOD([], HRESULT, "GetState", (["out"], POINTER(c_uint), "pdwState")),
            ]

        class IMMDeviceEnumerator(IUnknown):
            _iid_ = GUID(_IID_IMMDEVICE_ENUMERATOR)
            _methods_ = [
                COMMETHOD([], HRESULT, "EnumAudioEndpoints", (["in"], c_uint, "dataFlow"), (["in"], c_uint, "dwStateMask"), (["out"], POINTER(c_void_p), "ppDevices")),
                COMMETHOD([], HRESULT, "GetDefaultAudioEndpoint", (["in"], c_uint, "dataFlow"), (["in"], c_uint, "role"), (["out"], POINTER(POINTER(IMMDevice)), "ppEndpoint")),
            ]

        enumerator = comtypes.CoCreateInstance(
            GUID(_CLSID_MMDEVICE_ENUMERATOR),
            interface=IMMDeviceEnumerator,
            clsctx=CLSCTX_ALL,
        )
        device = enumerator.GetDefaultAudioEndpoint(0, 1)  # eRender=0, eMultimedia=1
        raw_ep = device.Activate(GUID(_IID_IAUDIO_ENDPOINT_VOLUME), CLSCTX_ALL, None)
        ep = raw_ep.QueryInterface(IAudioEndpointVolume)
        return True, ep
    except Exception:
        return False, None


def list_audio_devices() -> WindowsActionResult:
    """Discover Windows audio output/input devices and current master volume/mute state."""
    t0 = time.monotonic()
    master_vol_pct: int | None = None
    muted: bool | None = None
    ok_com, ep = _core_audio_endpoint()
    if ok_com and ep is not None:
        try:
            master_vol_pct = round(float(ep.GetMasterVolumeLevelScalar()) * 100)
            muted = bool(ep.GetMute())
        except Exception:
            pass
        finally:
            try:
                import comtypes  # type: ignore
                comtypes.CoUninitialize()
            except Exception:
                pass

    devices: list[dict[str, Any]] = []
    # Query PnP audio endpoints safely via PowerShell Get-CimInstance (no user input)
    try:
        ps_cmd = (
            "Get-CimInstance Win32_SoundDevice | "
            "Select-Object Name, Manufacturer, Status, DeviceID | ConvertTo-Json -Compress"
        )
        encoded = base64.b64encode(ps_cmd.encode("utf-16le")).decode("ascii")
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            capture_output=True, text=True, timeout=6.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode == 0 and res.stdout.strip():
            import json
            raw = json.loads(res.stdout.strip())
            if isinstance(raw, dict):
                raw = [raw]
            for item in raw:
                if isinstance(item, dict):
                    devices.append({
                        "name": str(item.get("Name") or ""),
                        "manufacturer": str(item.get("Manufacturer") or ""),
                        "status": str(item.get("Status") or ""),
                        "device_id": str(item.get("DeviceID") or ""),
                    })
    except Exception:
        pass

    return WindowsActionResult(
        success=True,
        action="list_audio_devices",
        verified=master_vol_pct is not None or bool(devices),
        data={
            "master_volume_pct": master_vol_pct,
            "muted": muted,
            "devices": devices,
        },
        duration_ms=(time.monotonic() - t0) * 1000.0,
    )


def set_master_volume(*, volume_pct: int | None = None, mute: bool | None = None) -> WindowsActionResult:
    """Set master Windows output volume (0-100) and/or mute state via Core Audio, with verification."""
    t0 = time.monotonic()
    ok_com, ep = _core_audio_endpoint()
    if not ok_com or ep is None:
        return WindowsActionResult(
            success=False, action="set_volume",
            error="Windows Core Audio endpoint is unavailable.",
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    try:
        if volume_pct is not None:
            clamped = max(0, min(100, int(volume_pct)))
            ep.SetMasterVolumeLevelScalar(clamped / 100.0, None)
        if mute is not None:
            ep.SetMute(1 if mute else 0, None)
        actual_pct = round(float(ep.GetMasterVolumeLevelScalar()) * 100)
        actual_mute = bool(ep.GetMute())
        verified = True
        if volume_pct is not None:
            verified = verified and abs(actual_pct - max(0, min(100, int(volume_pct)))) <= 2
        if mute is not None:
            verified = verified and (actual_mute == bool(mute))
        audit_windows_action(
            "set_volume",
            params={"volume_pct": volume_pct, "mute": mute},
            success=True, verified=verified,
        )
        return WindowsActionResult(
            success=True, action="set_volume", verified=verified,
            data={"master_volume_pct": actual_pct, "muted": actual_mute},
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except Exception as exc:
        audit_windows_action("set_volume", params={"volume_pct": volume_pct, "mute": mute}, success=False, error=str(exc))
        return WindowsActionResult(
            success=False, action="set_volume", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    finally:
        try:
            import comtypes  # type: ignore
            comtypes.CoUninitialize()
        except Exception:
            pass


def send_windows_notification(title: str, message: str, *, app_id: str = "SAM Companion") -> WindowsActionResult:
    """Send a native Windows Toast notification via WinRT ToastNotificationManager."""
    t0 = time.monotonic()
    safe_title = saxutils.escape((title or "SAM").strip()[:120])
    safe_msg = saxutils.escape((message or "").strip()[:400])
    safe_app = (app_id or "SAM Companion").replace("'", "")[:60]

    ps_script = f"""
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml('<toast><visual><binding template="ToastGeneric"><text>{safe_title}</text><text>{safe_msg}</text></binding></visual></toast>')
$toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{safe_app}').Show($toast)
"""
    try:
        encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            capture_output=True, text=True, timeout=6.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        ok = res.returncode == 0
        audit_windows_action(
            "send_notification",
            params={"title": safe_title},
            success=ok, verified=ok,
            error="" if ok else (res.stderr or "")[:200],
        )
        return WindowsActionResult(
            success=ok, action="send_notification", verified=ok,
            data={"title": title, "message": message},
            error="" if ok else (res.stderr or "Toast notification failed").strip(),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
    except Exception as exc:
        audit_windows_action("send_notification", params={"title": safe_title}, success=False, error=str(exc))
        return WindowsActionResult(
            success=False, action="send_notification", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
