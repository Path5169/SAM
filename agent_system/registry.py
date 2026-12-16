"""Tool specification and registry for SAM agents and runtime."""
from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable


class ToolValidationError(ValueError):
    """Raised when tool arguments fail schema validation."""


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _validate_tool_args(spec: ToolSpec, kwargs: dict[str, Any]) -> None:
    schema = spec.parameters
    if not isinstance(schema, dict):
        return
    props = schema.get("properties")
    if not isinstance(props, dict):
        props = {}
    required = schema.get("required") or []
    for req in required:
        if req not in kwargs or kwargs[req] is None:
            raise ToolValidationError(f"Tool '{spec.name}' missing required argument: '{req}'")

    additional = schema.get("additionalProperties")
    if additional is False or (additional is None and props):
        unknown = [k for k in kwargs if k not in props]
        if unknown:
            raise ToolValidationError(
                f"Tool '{spec.name}' received unexpected argument(s): {', '.join(unknown)}"
            )

    for key, val in kwargs.items():
        prop_schema = props.get(key)
        if not isinstance(prop_schema, dict):
            continue
        expected_type = prop_schema.get("type")
        if isinstance(expected_type, str) and not _matches_json_type(val, expected_type):
            raise ToolValidationError(
                f"Tool '{spec.name}' argument '{key}' expected {expected_type}, got {type(val).__name__}"
            )
        if isinstance(expected_type, list) and not any(_matches_json_type(val, t) for t in expected_type if isinstance(t, str)):
            raise ToolValidationError(
                f"Tool '{spec.name}' argument '{key}' expected one of {expected_type}, got {type(val).__name__}"
            )
        if "enum" in prop_schema and val not in prop_schema["enum"]:
            raise ToolValidationError(
                f"Tool '{spec.name}' argument '{key}' must be one of {prop_schema['enum']}"
            )
        if isinstance(val, str) and "minLength" in prop_schema and len(val) < int(prop_schema["minLength"]):
            raise ToolValidationError(
                f"Tool '{spec.name}' argument '{key}' must have length >= {prop_schema['minLength']}"
            )
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if "minimum" in prop_schema and val < prop_schema["minimum"]:
                raise ToolValidationError(
                    f"Tool '{spec.name}' argument '{key}' must be >= {prop_schema['minimum']}"
                )
            if "maximum" in prop_schema and val > prop_schema["maximum"]:
                raise ToolValidationError(
                    f"Tool '{spec.name}' argument '{key}' must be <= {prop_schema['maximum']}"
                )


@dataclass
class ToolSpec:
    """Metadata and callable for a registered SAM tool."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    fn: Callable[..., Any] = field(default=lambda **_: None)
    origin: str = "builtin"
    risk_tier: str = "read_only"
    graduated: bool = True
    idempotent: bool = False
    side_effect_class: str = ""
    verification_required: bool = False
    timeout_seconds: float = 30.0
    owner_agent: str | None = None


@dataclass
class ToolInvokeRecord:
    tool_name: str
    args: dict[str, Any]
    duration_s: float
    success: bool
    error: str | None = None


class ToolRegistry:
    """Central registry and authorized dispatcher for SAM tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._authorizer: Callable[[ToolSpec, dict[str, Any]], Any] | None = None
        self._execution_policy: Any = None
        self._listeners: list[Callable[[ToolSpec], Any]] = []
        self._invoke_listeners: list[Callable[[ToolInvokeRecord], Any]] = []

    def register(self, spec: ToolSpec, *, replace: bool = False) -> ToolSpec:
        if spec.name in self._tools and not replace:
            raise ValueError(f"Tool '{spec.name}' is already registered.")
        self._tools[spec.name] = spec
        for listener in list(self._listeners):
            try:
                listener(spec)
            except Exception:
                pass
        return spec

    def unregister(self, name: str) -> ToolSpec | None:
        return self._tools.pop(name, None)

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    resolve = get

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def all(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def set_authorizer(self, fn: Callable[[ToolSpec, dict[str, Any]], Any] | None) -> None:
        self._authorizer = fn

    def add_listener(self, fn: Callable[[ToolSpec], Any]) -> None:
        self._listeners.append(fn)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    async def invoke(self, name: str, **kwargs: Any) -> Any:
        spec = self._tools.get(name)
        if spec is None:
            raise KeyError(f"Unknown tool: '{name}'")
        _validate_tool_args(spec, kwargs)
        if self._authorizer is not None:
            self._authorizer(spec, kwargs)
        elif self._execution_policy is not None:
            self._execution_policy.authorize(spec, kwargs)
        t0 = time.monotonic()
        try:
            call_coro = spec.fn(**kwargs)
            if inspect.isawaitable(call_coro):
                timeout = getattr(spec, "timeout_seconds", 0.0) or 0.0
                if timeout > 0:
                    try:
                        result = await asyncio.wait_for(call_coro, timeout=float(timeout))
                    except asyncio.TimeoutError as exc:
                        # A bare TimeoutError has an empty message, which surfaced to the agent as a
                        # blank failure. The tool's real-world effect may still have happened.
                        raise TimeoutError(
                            f"Tool '{name}' timed out after {float(timeout):g}s; its outcome is NOT confirmed. "
                            "Verify before retrying."
                        ) from exc
                else:
                    result = await call_coro
            else:
                result = call_coro

            if getattr(result, "success", None) is False:
                err_msg = getattr(result, "error", None) or f"Tool '{name}' reported failure"
                raise RuntimeError(str(err_msg))
            if isinstance(result, dict) and result.get("success") is False:
                err_msg = result.get("error") or f"Tool '{name}' reported failure"
                raise RuntimeError(str(err_msg))

            rec = ToolInvokeRecord(
                tool_name=name,
                args=dict(kwargs),
                duration_s=round(time.monotonic() - t0, 4),
                success=True,
            )
            for listener in list(self._invoke_listeners):
                try:
                    listener(rec)
                except Exception:
                    pass
            return result
        except Exception as exc:
            rec = ToolInvokeRecord(
                tool_name=name,
                args=dict(kwargs),
                duration_s=round(time.monotonic() - t0, 4),
                success=False,
                error=str(exc),
            )
            for listener in list(self._invoke_listeners):
                try:
                    listener(rec)
                except Exception:
                    pass
            raise

    execute = invoke
