"""
plugin_system/schema.py

Turns a plain, type-hinted Python function signature into the JSON-Schema
`parameters` object PluginCapability already requires -- so a plugin author
writes ordinary typed functions instead of hand-authoring a JSON-Schema dict
alongside every one of them. This was the single largest source of plugin
boilerplate (see the pre-refactor plugins/youtube_studio/plugin.py, where
every capability's schema was written out by hand, once per capability).

Deliberately narrow: this covers the parameter shapes SAM's own plugins
actually use (str, int, float, bool, list/list[X], dict, Optional[X]), not
the full JSON-Schema/typing surface. A parameter shape this can't infer
raises PluginSchemaError -- naming the function and parameter -- at
decoration time, not a silently-wrong schema discovered later at tool-call
time. A capability can always fall back to an explicit `parameters=` schema
(see easy.py's `capability()`) when a signature is unusual.
"""
from __future__ import annotations

import inspect
import typing
from typing import Any, Callable, get_args, get_origin

from .errors import PluginError

_UnionType = getattr(typing, "_SpecialForm", None)  # unused; kept out of _PRIMITIVES below


class PluginSchemaError(PluginError):
    """A capability function's signature couldn't be turned into a
    JSON-Schema `parameters` object automatically."""


_PRIMITIVES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


def _is_optional_union(annotation: Any) -> tuple[bool, Any]:
    """Returns (True, inner_type) for Optional[X] / X | None; (False, annotation) otherwise."""
    origin = get_origin(annotation)
    if origin is typing.Union:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return True, args[0]
    return False, annotation


def _json_type_for(annotation: Any, *, fn_name: str, param_name: str) -> dict:
    if annotation is inspect.Parameter.empty:
        raise PluginSchemaError(
            f"{fn_name}({param_name}): no type hint -- add one, or pass an "
            f"explicit 'parameters' schema instead of relying on inference"
        )

    is_optional, annotation = _is_optional_union(annotation)

    if annotation in _PRIMITIVES:
        return {"type": _PRIMITIVES[annotation]}

    origin = get_origin(annotation)

    if origin in (list, tuple) or annotation in (list, tuple):
        item_args = get_args(annotation)
        item_schema = (
            _json_type_for(item_args[0], fn_name=fn_name, param_name=param_name)
            if item_args else {}
        )
        return {"type": "array", "items": item_schema}

    if origin is dict or annotation is dict:
        return {"type": "object"}

    if annotation is Any:
        # Deliberately permissive escape hatch -- Any means "accept
        # whatever, this capability validates it itself" rather than
        # forcing every parameter to fit a narrow inferred shape.
        return {}

    raise PluginSchemaError(
        f"{fn_name}({param_name}): type {annotation!r} isn't supported by "
        f"automatic schema inference -- give this capability an explicit "
        f"'parameters' override instead"
    )


def schema_from_signature(fn: Callable) -> dict:
    """Builds `{"type": "object", "properties": {...}, "required": [...]}`
    from fn's type-hinted signature.

    A parameter with a default value is optional; everything else is
    required. `*args`/`**kwargs` are skipped (nothing to describe). Write
    capability functions as plain top-level functions with real, typed
    parameters -- not `**kwargs` -- to get a useful schema out of this;
    `**kwargs`-only signatures produce an empty (but valid) schema.
    """
    try:
        hints = typing.get_type_hints(fn)
    except Exception as exc:
        raise PluginSchemaError(f"{fn.__name__}: could not resolve type hints ({exc})") from exc

    sig = inspect.signature(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        annotation = hints.get(name, param.annotation)
        properties[name] = _json_type_for(annotation, fn_name=fn.__name__, param_name=name)
        if param.default is inspect.Parameter.empty:
            required.append(name)

    return {"type": "object", "properties": properties, "required": required}
