"""Local Ollama model discovery and status enrichment."""
from __future__ import annotations

import asyncio
import json
import os
import urllib.request
from typing import Any


def _ollama_base_url() -> str:
    return (os.environ.get("SAM_OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")


def _fetch_json(url: str, timeout: float = 2.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


async def model_rows(catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge catalog entries with live local Ollama /api/tags and /api/ps state."""
    base = _ollama_base_url()
    tags_data = await asyncio.to_thread(_fetch_json, f"{base}/api/tags")
    try:
        ps_data = await asyncio.to_thread(_fetch_json, f"{base}/api/ps")
    except Exception:
        ps_data = {"models": []}

    installed: dict[str, dict[str, Any]] = {}
    for m in tags_data.get("models") or []:
        name = str(m.get("name") or "")
        if name:
            installed[name] = m

    running_names = {
        str(m.get("name") or "") for m in (ps_data.get("models") or []) if m.get("name")
    }

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in catalog:
        row = dict(entry)
        mid = str(row.get("id") or row.get("name") or "")
        seen.add(mid)
        info = installed.get(mid)
        if info is not None:
            row["installed"] = True
            row["running"] = mid in running_names
            size_bytes = float(info.get("size") or 0)
            if size_bytes > 0:
                row["size_gb"] = round(size_bytes / (1024 ** 3), 2)
        else:
            row.setdefault("installed", False)
            row["running"] = mid in running_names
        rows.append(row)

    for name, info in installed.items():
        if name not in seen:
            size_bytes = float(info.get("size") or 0)
            rows.append({
                "id": name,
                "name": name,
                "installed": True,
                "running": name in running_names,
                "size_gb": round(size_bytes / (1024 ** 3), 2) if size_bytes > 0 else 0.0,
            })
    return rows
