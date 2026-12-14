"""tools/ui/main_hub.py: Start SAM Hub with Flet dashboard.

Run:  python tools/ui/main_hub.py
"""
import sys
from pathlib import Path
if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hub.flet_dashboard import run_hub

if __name__ == "__main__":
    run_hub()
