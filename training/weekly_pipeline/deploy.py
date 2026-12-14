"""
training/weekly_pipeline/deploy.py

Points a stable `current` symlink/marker at the newly trained adapter,
after it's passed the eval gate. Keeps the previous adapter on disk
(not deleted) so a bad deploy can be rolled back by hand -- weekly
retraining without a rollback path is how you end up debugging why SAM
got worse three Sundays ago.
"""
from __future__ import annotations

import json
from pathlib import Path


def deploy(adapter_output_dir: Path, new_adapter_path: Path, week_id: str) -> None:
    current_marker = adapter_output_dir / "current.json"
    previous = None
    if current_marker.exists():
        previous = json.loads(current_marker.read_text())["adapter_path"]

    current_marker.write_text(json.dumps({
        "adapter_path": str(new_adapter_path),
        "week_id": week_id,
        "previous_adapter_path": previous,
    }, indent=2))


def rollback(adapter_output_dir: Path) -> str:
    current_marker = adapter_output_dir / "current.json"
    data = json.loads(current_marker.read_text())
    previous = data.get("previous_adapter_path")
    if not previous:
        raise RuntimeError("No previous adapter recorded -- nothing to roll back to.")
    current_marker.write_text(json.dumps({
        "adapter_path": previous,
        "week_id": "rollback",
        "previous_adapter_path": data["adapter_path"],
    }, indent=2))
    return previous
