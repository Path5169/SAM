"""Windows UI Automation (UIA) & Accessibility interaction."""
from __future__ import annotations

import time
from typing import Any

from .models import WindowsActionResult, audit_windows_action


def _uia_module():
    import uiautomation as auto  # type: ignore
    return auto


def _find_window(auto: Any, window_title: str | None) -> Any:
    if not window_title:
        return auto.GetForegroundControl()
    needle = window_title.strip().lower()
    win = auto.WindowControl(searchDepth=1, SubName=window_title)
    if win.Exists(maxSearchSeconds=1.5):
        return win
    root = auto.GetRootControl()
    for child in root.GetChildren():
        name = (child.Name or "").strip()
        if needle in name.lower():
            return child
    return None


def inspect_ui_tree(
    window_title: str | None = None,
    *,
    max_depth: int = 3,
    max_nodes: int = 60,
) -> WindowsActionResult:
    """Return a structured UI Automation element tree with accessibility attributes."""
    t0 = time.monotonic()
    try:
        auto = _uia_module()
        with auto.UIAutomationInitializerInThread():
            root = _find_window(auto, window_title)
            if root is None:
                return WindowsActionResult(
                    success=False, action="ui_tree",
                    error=f"No window matching '{window_title}' found.",
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                )
            nodes: list[dict[str, Any]] = []
            bounded_depth = max(1, min(int(max_depth), 6))
            bounded_nodes = max(5, min(int(max_nodes), 150))

            def _walk(ctrl: Any, depth: int) -> None:
                if len(nodes) >= bounded_nodes or depth > bounded_depth:
                    return
                try:
                    rect = ctrl.BoundingRectangle
                    bounds = (
                        {"left": rect.left, "top": rect.top, "right": rect.right, "bottom": rect.bottom}
                        if rect else None
                    )
                    nodes.append({
                        "depth": depth,
                        "control_type": str(ctrl.ControlTypeName or ""),
                        "name": str(ctrl.Name or "")[:120],
                        "automation_id": str(ctrl.AutomationId or "")[:80],
                        "is_enabled": bool(getattr(ctrl, "IsEnabled", True)),
                        "is_offscreen": bool(getattr(ctrl, "IsOffscreen", False)),
                        "bounds": bounds,
                    })
                except Exception:
                    return
                if depth < bounded_depth:
                    try:
                        for ch in ctrl.GetChildren():
                            if len(nodes) >= bounded_nodes:
                                break
                            _walk(ch, depth + 1)
                    except Exception:
                        pass

            _walk(root, 0)
            return WindowsActionResult(
                success=True, action="ui_tree", verified=True,
                data={"window": str(root.Name or ""), "nodes": nodes, "count": len(nodes)},
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
    except Exception as exc:
        return WindowsActionResult(
            success=False, action="ui_tree", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )


def _find_control(root: Any, *, name: str = "", automation_id: str = "", control_type: str = "") -> Any:
    target_name = (name or "").strip().lower()
    target_aid = (automation_id or "").strip().lower()
    target_ct = (control_type or "").strip().lower()

    queue = [(root, 0)]
    visited = 0
    while queue and visited < 350:
        ctrl, depth = queue.pop(0)
        visited += 1
        try:
            cname = (ctrl.Name or "").strip().lower()
            caid = (ctrl.AutomationId or "").strip().lower()
            cct = (ctrl.ControlTypeName or "").strip().lower()
            name_ok = not target_name or target_name in cname
            aid_ok = not target_aid or target_aid == caid
            ct_ok = not target_ct or target_ct in cct
            if name_ok and aid_ok and ct_ok and (target_name or target_aid):
                return ctrl
            if depth < 6:
                for ch in ctrl.GetChildren():
                    queue.append((ch, depth + 1))
        except Exception:
            continue
    return None


def invoke_ui_element(
    *,
    name: str = "",
    automation_id: str = "",
    control_type: str = "",
    window_title: str | None = None,
) -> WindowsActionResult:
    """Invoke/click a UI element preferring native UIA Invoke/Toggle patterns over coordinates."""
    t0 = time.monotonic()
    if not name and not automation_id:
        return WindowsActionResult(
            success=False, action="ui_click",
            error="Either 'name' or 'automation_id' is required.",
        )
    try:
        auto = _uia_module()
        with auto.UIAutomationInitializerInThread():
            root = _find_window(auto, window_title)
            if root is None:
                res = WindowsActionResult(
                    success=False, action="ui_click",
                    error=f"No window matching '{window_title}' found.",
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                )
                audit_windows_action("ui_click", params={"name": name, "automation_id": automation_id}, success=False, error=res.error)
                return res
            ctrl = _find_control(root, name=name, automation_id=automation_id, control_type=control_type)
            if ctrl is None:
                res = WindowsActionResult(
                    success=False, action="ui_click",
                    error=f"UI element not found (name={name!r}, automation_id={automation_id!r}).",
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                )
                audit_windows_action("ui_click", params={"name": name, "automation_id": automation_id}, success=False, error=res.error)
                return res

            method = "uia_invoke"
            invoked = False
            try:
                inv = ctrl.GetInvokePattern()
                if inv is not None:
                    inv.Invoke()
                    invoked = True
            except Exception:
                invoked = False

            if not invoked:
                try:
                    tog = ctrl.GetTogglePattern()
                    if tog is not None:
                        tog.Toggle()
                        invoked = True
                        method = "uia_toggle"
                except Exception:
                    invoked = False

            if not invoked:
                ctrl.Click(simulateMove=False)
                method = "uia_click"
                invoked = True

            audit_windows_action(
                "ui_click",
                params={"name": name, "automation_id": automation_id, "method": method},
                success=True, verified=invoked,
            )
            return WindowsActionResult(
                success=True, action="ui_click", verified=invoked,
                data={"name": str(ctrl.Name or ""), "control_type": str(ctrl.ControlTypeName or ""), "method": method},
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
    except Exception as exc:
        audit_windows_action("ui_click", params={"name": name, "automation_id": automation_id}, success=False, error=str(exc))
        return WindowsActionResult(
            success=False, action="ui_click", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )


def set_ui_element_value(
    text: str,
    *,
    name: str = "",
    automation_id: str = "",
    window_title: str | None = None,
) -> WindowsActionResult:
    """Set text in a UI element via UIA ValuePattern, falling back to focus + SendKeys."""
    t0 = time.monotonic()
    if not name and not automation_id:
        return WindowsActionResult(
            success=False, action="ui_type",
            error="Either 'name' or 'automation_id' is required.",
        )
    try:
        auto = _uia_module()
        with auto.UIAutomationInitializerInThread():
            root = _find_window(auto, window_title)
            if root is None:
                return WindowsActionResult(
                    success=False, action="ui_type",
                    error=f"No window matching '{window_title}' found.",
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                )
            ctrl = _find_control(root, name=name, automation_id=automation_id)
            if ctrl is None:
                return WindowsActionResult(
                    success=False, action="ui_type",
                    error=f"UI element not found (name={name!r}, automation_id={automation_id!r}).",
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                )
            method = "uia_value_pattern"
            verified = False
            try:
                vp = ctrl.GetValuePattern()
                if vp is not None:
                    vp.SetValue(text)
                    try:
                        verified = (vp.Value or "") == text
                    except Exception:
                        verified = True
            except Exception:
                method = "uia_send_keys"
                ctrl.SetFocus()
                ctrl.SendKeys(text, waitTime=0.02)
                verified = True

            audit_windows_action(
                "ui_type",
                params={"name": name, "automation_id": automation_id, "method": method, "length": len(text)},
                success=True, verified=verified,
            )
            return WindowsActionResult(
                success=True, action="ui_type", verified=verified,
                data={"name": str(ctrl.Name or ""), "method": method},
                duration_ms=(time.monotonic() - t0) * 1000.0,
            )
    except Exception as exc:
        audit_windows_action("ui_type", params={"name": name, "automation_id": automation_id}, success=False, error=str(exc))
        return WindowsActionResult(
            success=False, action="ui_type", error=str(exc),
            duration_ms=(time.monotonic() - t0) * 1000.0,
        )
