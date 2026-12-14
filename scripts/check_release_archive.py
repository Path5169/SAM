"""Check that a distributable ZIP contains SAM's runtime import graph.

Run this against the actual archive, not the checkout: source-tree tests cannot
detect missing Python packages caused by an overbroad packaging exclusion.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile


def check_archive(archive: Path) -> None:
    with tempfile.TemporaryDirectory() as temp:
        destination = Path(temp)
        with ZipFile(archive) as package:
            private = [name for name in package.namelist()
                       if name.startswith(("SAM/data/", "SAM/reports/", "SAM/.sam_engineering/"))
                       or name.endswith((".db", ".log", ".jsonl"))
                       or "/.env" in name or name.endswith("/sam_llm_config.bat")]
            if private:
                raise RuntimeError(f"ZIP contains {len(private)} private runtime artifacts")
            package.extractall(destination)
        root = destination / "SAM"
        if not (root / "sam.py").is_file():
            raise RuntimeError("ZIP does not contain SAM/sam.py")
        for package in (
            "runtime/models", "runtime/io_gateway/models",
            "perception/models", "brain/knowledge_acquisition_mastery/models",
        ):
            if not (root / package / "__init__.py").is_file():
                raise RuntimeError(f"ZIP missing Python package: {package}")
        probe = (
            "from runtime.voice.engines import LocalSpeechEngine\n"
            "from runtime.events.bridge_events import EventBusEventBridge\n"
            "from runtime.models.events import RuntimeEvent\n"
            "print('archive startup imports OK')\n"
        )
        subprocess.run([sys.executable, "-c", probe], cwd=root, check=True, timeout=30)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/check_release_archive.py path/to/SAM.zip")
    check_archive(Path(sys.argv[1]).resolve())
