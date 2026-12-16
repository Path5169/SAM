"""Tool specification and registry for SAM agents and runtime."""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable


_invocation_scope: ContextVar[dict[str, Any]] = ContextVar("sam_tool_invocation_scope", default={})


@contextmanager
def invocation_scope(*, project_id: str | None = None, trust_level: Any = None, task_id: str | None = None):
    """Set the data-origin scope for tool calls in this async context."""
    current = dict(_invocation_scope.get())
    if project_id is not None:
        current["project_id"] = project_id
    if trust_level is not None:
        current["trust_level"] = trust_level
    if task_id is not None:
        current["task_id"] = task_id
    token = _invocation_scope.set(current)
    try:
        yield
    finally:
        _invocation_scope.reset(token)


def arguments_hash(kwargs: dict[str, Any]) -> str:
    """Stable hash of tool arguments, used to bind approvals to exact arguments."""
    try:
        canonical = json.dumps(kwargs, sort_keys=True, default=str, separators=(",", ":"))
    except Exception:
        canonical = repr(sorted((str(k), repr(v)) for k, v in kwargs.items()))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def result_has_proof(result: Any) -> bool:
    """Return True when a tool result carries explicit verification proof."""
    keys = ("verified", "readback", "proof")
    if isinstance(result, dict):
        return any(result.get(k) not in (None, False, "", [], {}) for k in keys)
    return any(getattr(result, k, None) not in (None, False, "", [], {}) for k in keys)


def classify_tool_result(result: Any) -> tuple[bool, str]:
    """Classify a tool result without trusting the invocation alone.

    Returns (passed, detail). `passed` is False only on an explicit failure
    signal. A result with no success or failure marker stays passed=True but
    the detail says it is unconfirmed.
    """
    failure_statuses = {"failed", "failure", "error", "denied", "rejected"}
    if isinstance(result, dict):
        success = result.get("success")
        status = str(result.get("status") or "").strip().lower()
        error = result.get("error") or result.get("detail") or result.get("message") or status
        if success is False:
            return False, f"Tool reported failure: {error}"
        if status in failure_statuses:
            return False, f"Tool reported status '{status}': {error}"
        if success is True:
            return True, "Tool returned success=True"
        if result_has_proof(result):
            return True, "Tool returned verification proof"
        return True, "Unconfirmed: tool returned a result with no explicit success or failure signal"
    success = getattr(result, "success", None)
    status = str(getattr(result, "status", "") or "").strip().lower()
    error = getattr(result, "error", None) or status
    if success is False:
        return False, f"Tool reported failure: {error}"
    if status in failure_statuses:
        return False, f"Tool reported status '{status}': {error}"
    if success is True:
        return True, "Tool returned success=True"
    if result_has_proof(result):
        return True, "Tool returned verification proof"
    return True, "Unconfirmed: tool returned a result with no explicit success or failure signal"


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
    outcome: str = "ok"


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
            scope = _invocation_scope.get()
            extra: dict[str, Any] = {"params_hash": arguments_hash(kwargs)}
            for key in ("project_id", "trust_level", "task_id"):
                if scope.get(key) is not None:
                    extra[key] = scope[key]
            try:
                sig = inspect.signature(self._authorizer)
                params = sig.parameters
                if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    self._authorizer(spec, kwargs, **extra)
                else:
                    accepted = {k: v for k, v in extra.items() if k in params}
                    self._authorizer(spec, kwargs, **accepted)
            except (TypeError, ValueError):
                self._authorizer(spec, kwargs)
        elif self._execution_policy is not None:
            self._execution_policy.authorize(spec, kwargs)
        t0 = time.monotonic()
        try:
            timeout = getattr(spec, "timeout_seconds", 0.0) or 0.0
            if inspect.iscoroutinefunction(spec.fn):
                call = spec.fn(**kwargs)
            elif timeout > 0:
                try:
                    call = await asyncio.wait_for(
                        asyncio.to_thread(spec.fn, **kwargs), timeout=float(timeout)
                    )
                except asyncio.TimeoutError as exc:
                    raise TimeoutError(
                        f"Tool '{name}' timed out after {float(timeout):g}s; its outcome is NOT confirmed. "
                        "Verify before retrying."
                    ) from exc
            else:
                call = await asyncio.to_thread(spec.fn, **kwargs)
            if inspect.isawaitable(call):
                if timeout > 0:
                    try:
                        result = await asyncio.wait_for(call, timeout=float(timeout))
                    except asyncio.TimeoutError as exc:
                        # A bare TimeoutError has an empty message, which surfaced to the agent as a
                        # blank failure. The tool's real-world effect may still have happened.
                        raise TimeoutError(
                            f"Tool '{name}' timed out after {float(timeout):g}s; its outcome is NOT confirmed. "
                            "Verify before retrying."
                        ) from exc
                else:
                    result = await call
            else:
                result = call

            if getattr(result, "success", None) is False:
                err_msg = getattr(result, "error", None) or f"Tool '{name}' reported failure"
                raise RuntimeError(str(err_msg))
            if isinstance(result, dict) and result.get("success") is False:
                err_msg = result.get("error") or f"Tool '{name}' reported failure"
                raise RuntimeError(str(err_msg))

            passed, detail = classify_tool_result(result)
            outcome = "failed" if not passed else ("unconfirmed" if detail.startswith("Unconfirmed") else "ok")
            rec = ToolInvokeRecord(
                tool_name=name,
                args=dict(kwargs),
                duration_s=round(time.monotonic() - t0, 4),
                success=True,
                outcome=outcome,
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
                outcome="failed",
            )
            for listener in list(self._invoke_listeners):
                try:
                    listener(rec)
                except Exception:
                    pass
            raise

    execute = invoke
