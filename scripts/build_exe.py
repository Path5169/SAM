"""Build SAM's future Windows EXE without changing the development workflow.

Usage on a Windows development machine:
    python scripts/build_exe.py

This script intentionally does not install dependencies or bundle model
weights, Blender, FFmpeg, Ollama, credentials, databases, logs, or user data.
Those remain external and are discovered/configured at runtime.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "packaging" / "sam.spec"


def main() -> int:
    if sys.platform != "win32":
        print("ERROR: SAM's production EXE build is intended to run on Windows.", file=sys.stderr)
        return 2
    pyinstaller = shutil.which("pyinstaller")
    if not pyinstaller:
        print("ERROR: PyInstaller is not installed in this environment.", file=sys.stderr)
        print("Install it in the SAM development environment, then rerun this script.", file=sys.stderr)
        return 2
    cmd = [pyinstaller, "--noconfirm", "--clean", str(SPEC)]
    print("Building SAM one-folder distribution...")
    print("Command:", " ".join(cmd))
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
