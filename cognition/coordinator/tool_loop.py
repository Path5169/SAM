"""Shared bounded multi-step tool-calling loop for Brain and CognitiveCoordinator."""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from brain.executive.turn_context import get_progress_callback
from intelligence.gateway.schemas import InferenceRequest, InferenceRole

logger = logging.getLogger("sam.cognition.tool_loop")

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)


def _extract_tool_call(text: str) -> tuple[str, Any] | None:
    raw = (text or "").strip()
    candidates: list[str] = []
    m = _JSON_BLOCK_RE.search(raw)
    if m:
        candidates.append(m.group(1))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str) and obj["tool"].strip():
            raw_args = obj.get("args") if "args" in obj else obj.get("arguments")
            args = {} if raw_args is None else raw_args
            return obj["tool"].strip(), args

    decoder = json.JSONDecoder()
    idx = raw.find("{")
    while idx != -1:
        try:
            obj, _end = decoder.raw_decode(raw, idx)
            if isinstance(obj, dict) and isinstance(obj.get("tool"), str) and obj["tool"].strip():
                raw_args = obj.get("args") if "args" in obj else obj.get("arguments")
                args = {} if raw_args is None else raw_args
                return obj["tool"].strip(), args
        except Exception:
            pass
        idx = raw.find("{", idx + 1)
    return None


def _format_tool_catalog(tool_registry: Any) -> str:
    if tool_registry is None or not hasattr(tool_registry, "all"):
        return ""
    specs = tool_registry.all()
    if not specs:
        return ""
    lines = [
        "Available local tools (use ONLY when you need real machine/file/mail data; never invent tool output):",
    ]
    for s in specs[:50]:
        params = s.parameters or {}
        props = params.get("properties") or {}
        required = set(params.get("required") or ())
        arg_parts = []
        for k, meta in props.items():
            t = meta.get("type", "any") if isinstance(meta, dict) else "any"
            if k in required:
                arg_parts.append(f"{k}: {t} [required]")
            else:
                arg_parts.append(f"{k}?: {t}")
        arg_sig = ", ".join(arg_parts)
        lines.append(f"- {s.name}({arg_sig}): {s.description[:160]}")
    lines.append(
        'To call a tool, respond ONLY with JSON: {"tool": "<tool_name>", "args": {<arguments>}}. '
        "Otherwise respond directly to the user in plain text."
    )
    return "\n".join(lines)


async def run_tool_loop(
    *,
    model_gateway: Any,
    system_prompt: str,
    messages: list[dict[str, str]],
    tool_registry: Any = None,
    role: InferenceRole = InferenceRole.CHAT,
    max_steps: int = 5,
    preferred_model: str | None = None,
) -> tuple[str, list[str]]:
    """Run a bounded multi-step model + tool loop via UnifiedModelGateway.

    Returns (final_text, tools_invoked). Propagates ApprovalRequired so callers
    can pause for explicit user confirmation.
    """
    if model_gateway is None or not hasattr(model_gateway, "generate"):
        raise RuntimeError("No local model gateway is configured.")

    if hasattr(model_gateway, "initialize") and not getattr(model_gateway, "_initialized", True):
        await model_gateway.initialize()

    model_name = preferred_model or os.environ.get("SAM_LLM_MODEL", "qwen2.5:7b")
    tool_catalog = _format_tool_catalog(tool_registry)
    full_system = f"{system_prompt}\n\n{tool_catalog}".strip() if tool_catalog else system_prompt

    convo = list(messages)
    tools_invoked: list[str] = []
    progress_cb = get_progress_callback()
    last_call_sig: str | None = None

    for step in range(max(1, max_steps)):
        req = InferenceRequest(
            system_prompt=full_system,
            messages=convo,
            role=role,
            preferred_model=model_name,
        )
        result = await model_gateway.generate(req)
        try:
            from runtime.core.turn_model_trace import set_model_trace
            set_model_trace(
                getattr(result, "model_id", "") or getattr(result, "model_used", "") or model_name,
                "ollama",
            )
        except Exception:
            pass

        text = str(getattr(result, "text", "") or "").strip()
        err = getattr(result, "error", "")
        if not text and err:
            raise RuntimeError(f"Model inference failed: {err}")

        tool_call = _extract_tool_call(text) if tool_registry is not None else None
        if tool_call is None:
            return text, tools_invoked

        tool_name, args = tool_call
        if tool_registry.get(tool_name) is None:
            convo.append({"role": "assistant", "content": text})
            convo.append({
                "role": "user",
                "content": f"[System]: Tool '{tool_name}' does not exist. Use only registered tools or answer directly.",
            })
            continue

        if not isinstance(args, dict):
            convo.append({"role": "assistant", "content": text})
            convo.append({
                "role": "user",
                "content": f"[System]: Invalid arguments for '{tool_name}': 'args' must be a JSON object.",
            })
            continue

        call_sig = f"{tool_name}:{json.dumps(args, sort_keys=True, default=str)}"
        if call_sig == last_call_sig:
            convo.append({"role": "assistant", "content": text})
            convo.append({
                "role": "user",
                "content": f"[System]: You already called '{tool_name}' with the exact same arguments in the previous step. Use the observed result above or try a different step/answer directly.",
            })
            continue
        last_call_sig = call_sig

        if progress_cb is not None:
            try:
                progress_cb({"phase": "tool_call", "step": step + 1, "tool": tool_name})
            except Exception:
                pass

        try:
            tool_out = await tool_registry.invoke(tool_name, **args)
            tools_invoked.append(tool_name)
            obs = str(tool_out)[:4000]
            convo.append({"role": "assistant", "content": text})
            convo.append({
                "role": "user",
                "content": f"[Observed Tool Result for {tool_name}]: {obs}\nUse this verified result to continue or answer the user.",
            })
        except Exception as exc:
            if exc.__class__.__name__ == "ApprovalRequired":
                raise
            convo.append({"role": "assistant", "content": text})
            convo.append({
                "role": "user",
                "content": f"[Observed Tool Error for {tool_name}]: {exc}\nFix the arguments or report the failure honestly without claiming success.",
            })

    if tools_invoked:
        convo.append({
            "role": "user",
            "content": "[System]: Step limit reached. Summarize ONLY the verified tool results above and state clearly what remains unfinished.",
        })
        synth_req = InferenceRequest(
            system_prompt=system_prompt,
            messages=convo,
            role=role,
            preferred_model=model_name,
        )
        synth_res = await model_gateway.generate(synth_req)
        synth_text = str(getattr(synth_res, "text", "") or "").strip()
        if synth_text:
            return synth_text, tools_invoked

    return "I reached the step limit while working on this request.", tools_invoked
