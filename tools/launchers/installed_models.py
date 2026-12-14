"""Pick installed local models for specialized tasks without downloading."""
from __future__ import annotations


def pick_installed_model(models: list[dict], role: str) -> str | None:
    tokens = {
        'coding': ('coder', 'starcoder', 'codellama', 'codegemma'),
        'vision': ('-vl', 'vl:', 'vision', 'llava', 'moondream', 'bakllava'),
    }[role]
    candidates = [item for item in models if isinstance(item.get('name'), str)
                  and any(token in item['name'].lower() for token in tokens)]
    # Prefer the smaller installed model on machines with limited VRAM.
    candidates.sort(key=lambda item: (item.get('size') or 10**18, item['name']))
    return candidates[0]['name'] if candidates else None
