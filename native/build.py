"""Build the SAM Rust native extension (sam_native.pyd) into the repository root."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

NATIVE_DIR = Path(__file__).resolve().parent
REPO_ROOT = NATIVE_DIR.parent


def main() -> int:
    cmd = ["cargo", "build", "--release", "-p", "sam_native_py"]
    res = subprocess.run(cmd, cwd=NATIVE_DIR)
    if res.returncode != 0:
        return res.returncode

    dll = NATIVE_DIR / "target" / "release" / "sam_native.dll"
    if not dll.is_file():
        print(f"Expected built DLL not found: {dll}", file=sys.stderr)
        return 1

    pyd = REPO_ROOT / "sam_native.pyd"
    shutil.copy2(dll, pyd)
    print(f"Installed native extension: {pyd} ({pyd.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
