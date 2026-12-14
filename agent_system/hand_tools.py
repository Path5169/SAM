"""Local filesystem hand tools gated by WorkspacePolicy and ExecutionPolicy."""
from __future__ import annotations

import asyncio
from pathlib import Path

from .registry import ToolRegistry, ToolSpec
from .workspace_policy import WorkspacePolicy, default_policy


def register_hand_tools(
    registry: ToolRegistry,
    *,
    workspace_policy: WorkspacePolicy | None = None,
) -> list[str]:
    policy = workspace_policy or default_policy()

    async def _read_file(path: str, max_chars: int = 32768) -> str:
        target = policy.check(path, write=False)
        text = await asyncio.to_thread(target.read_text, encoding="utf-8", errors="replace")
        return text[:max_chars]

    async def _list_dir(path: str) -> str:
        target = policy.check(path, write=False)
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {target}")
        entries = await asyncio.to_thread(lambda: sorted(p.name for p in target.iterdir()))
        return ", ".join(entries[:100]) if entries else "(empty directory)"

    async def _create_file(path: str) -> str:
        target = policy.check(path, write=True)
        await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(target.touch, exist_ok=True)
        return f"Created {target}"

    async def _write_file(path: str, content: str) -> str:
        target = policy.check(path, write=True)
        await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(target.write_text, content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {target}"

    async def _append_file(path: str, content: str) -> str:
        target = policy.check(path, write=True)
        await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)

        def _write() -> None:
            with target.open("a", encoding="utf-8") as fh:
                fh.write(content)

        await asyncio.to_thread(_write)
        return f"Appended {len(content)} characters to {target}"

    async def _delete_file(path: str) -> str:
        target = policy.check(path, write=True)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {target}")
        if target.is_dir():
            raise IsADirectoryError(f"Refusing to delete directory: {target}")
        await asyncio.to_thread(target.unlink)
        return f"Deleted {target}"

    specs = [
        ToolSpec(
            name="hand.read_file",
            description="Read text from an allowed local file.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "max_chars": {"type": "integer"}},
                "required": ["path"],
            },
            fn=_read_file,
            risk_tier="read_only",
            idempotent=True,
        ),
        ToolSpec(
            name="hand.list_dir",
            description="List entries in an allowed local directory.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            fn=_list_dir,
            risk_tier="read_only",
            idempotent=True,
        ),
        ToolSpec(
            name="hand.create_file",
            description="Create an empty file inside an allowed workspace path.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            fn=_create_file,
            risk_tier="reversible",
        ),
        ToolSpec(
            name="hand.write_file",
            description="Write text content to a file inside an allowed workspace path.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            fn=_write_file,
            risk_tier="reversible",
        ),
        ToolSpec(
            name="hand.append_file",
            description="Append text to a file inside an allowed workspace path.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            fn=_append_file,
            risk_tier="reversible",
        ),
        ToolSpec(
            name="hand.delete_file",
            description="Delete a single file inside an allowed workspace path (requires approval).",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            fn=_delete_file,
            risk_tier="destructive",
        ),
    ]
    names = []
    for spec in specs:
        registry.register(spec, replace=True)
        names.append(spec.name)
    return names
