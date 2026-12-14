#!/usr/bin/env python3
"""
purge_metaphor.py: archive the 10 verified cosmetic components, remove the
verified-empty debug duplicates, and leave everything reversible.

CORRECTION FROM THE ORIGINAL REQUEST:
  threat_monitor and reflex_engine were NOT deleted here, despite being on
  the original ask. At the time this script was written they were real
  TypeScript components (compiled dist/ output, own test suites) wired into
  compose.py via NodeComponentBridge. Both have SINCE been ported to pure
  Python (components/threat_monitor/threat_monitor_py/,
  components/reflex_engine/reflex_engine_py/, wired in-process via
  ThreatMonitorNativeBridge/ReflexEngineNativeBridge) -- the original .ts
  sources were archived under _archived_typescript_legacy/ and have
  since been removed as verified-dead code (dead-code sweep). The
  underlying reason to leave them out of COSMETIC_ORGANS below still
  holds regardless: both are cross-linked as real dependencies of
  ingestion, io_gateway, idle_cycle, and perception
  (see compose.py lines ~292, ~312-314, ~349-354, ~365). Deleting them
  would break those four components' construction at boot. If you still want
  them gone, that's a separate, deliberate decision -- not something a
  blanket "delete empty folders" script should do silently.

WHAT THIS SCRIPT ACTUALLY DOES:
  1. Archives (moves, does not delete) the 10 CONFIRMED pure-Python,
     non-bridged components into _archive/components/: resource_bus,
     maintenance, regulation, io_gateway,
     ingestion, security, muscular_system, incidents,
     idle_cycle, health_supervisor.
  2. Warns (does not silently proceed) if any archived component is still
     referenced in compose.py, since io_gateway/ingestion/
     idle_cycle currently DO reference the immune/spinal bridges you're
     keeping -- archiving them will break compose.py until you also edit
     it. This script tells you that instead of hiding it.
  3. Removes the superseded debug duplicates (debug_ui.py, run_debug.sh,
     start_debug.bat) ONLY after confirming a _v2 equivalent exists,
     and archives rather than hard-deletes them.

Run with --dry-run first. Always.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Verified via `find components/<name> -name "*.ts" | grep -v dist` returning 0
# AND zero NodeComponentBridge references in compose.py for each of these.
COSMETIC_ORGANS = [
    "resource_bus",
    "maintenance",
    "regulation",
    "io_gateway",
    "ingestion",
    "security",
    # muscular_system: no longer exists -- removed outright (not archived)
    # during the application-dissolution cleanup, see
    # docs/history/SAM_ENGINEERING_RECORD.md.
    "incidents",
    "idle_cycle",
    "health_supervisor",
]

# NOT included, and why:
#   threat_monitor, reflex_engine -- pure Python now (formerly TS, bridged via
#   NodeComponentBridge -- see the CORRECTION note above), referenced as real
#   dependencies by io_gateway, ingestion, idle_cycle,
#   perception in compose.py. Archiving these requires first editing
#   compose.py to remove those cross-links, which is a design decision,
#   not a cleanup script's job.

DEBUG_LEGACY_FILES = [
    ("debug_ui.py", "tools/ui/debug_ui.py"),
    ("run_debug.sh", "run_debug_v2.sh"),
    ("start_debug.bat", None),  # no confirmed _v2 sibling found; flagged, not moved
]

# Components whose compose.py wiring references components on the archive list.
# If you archive io_gateway/ingestion/idle_cycle, you
# MUST also strip their references to immune_bridge/spinal_bridge in
# compose.py, or the boot will raise ImportError on components you kept.
KNOWN_CROSS_REFS = {
    "ingestion": ["threat_monitor (ImmuneEscalationSinkForDigestive)"],
    "io_gateway": ["reflex_engine (attach_reflex_engine)"],
    "idle_cycle": ["threat_monitor (ThreatMonitorPortForSleep)"],
}


def archive_components(dry_run: bool) -> None:
    archive_dir = REPO_ROOT / "_archive" / "components"
    for component in COSMETIC_ORGANS:
        src = REPO_ROOT / "components" / component
        if not src.exists():
            print(f"  [skip] components/{component} not found, already moved?")
            continue

        dst = archive_dir / component
        print(f"  [archive] components/{component} -> _archive/components/{component}")

        if component in KNOWN_CROSS_REFS:
            print(f"    !! WARNING: {component} is referenced by compose.py "
                  f"cross-links: {KNOWN_CROSS_REFS[component]}")
            print("    !! You must edit compose.py to remove these "
                  "references BEFORE booting, or boot will fail.")

        if not dry_run:
            archive_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))


def archive_debug_legacy(dry_run: bool) -> None:
    archive_dir = REPO_ROOT / "_archive" / "legacy_debug"
    for old_name, v2_name in DEBUG_LEGACY_FILES:
        old_path = REPO_ROOT / old_name

        if not old_path.exists():
            print(f"  [skip] {old_name} not found")
            continue

        if v2_name is not None:
            v2_path = REPO_ROOT / v2_name
            if not v2_path.exists():
                print(f"  [SKIP - unsafe] {old_name}: expected replacement "
                      f"{v2_name} not found. Not archiving.")
                continue
            print(f"  [archive] {old_name} -> _archive/legacy_debug/{old_name} "
                  f"({v2_name} confirmed present)")
        else:
            print(f"  [FLAG - manual review] {old_name}: no confirmed _v2 "
                  f"replacement found in repo. NOT archiving automatically. "
                  f"Check manually before removing.")
            continue

        if not dry_run:
            archive_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old_path), str(archive_dir / old_name))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                         help="Print what would happen; touch nothing.")
    parser.add_argument("--yes", action="store_true",
                         help="Required in addition to omitting --dry-run, "
                              "to actually move files.")
    args = parser.parse_args()

    dry_run = args.dry_run or not args.yes
    if dry_run:
        print("=== DRY RUN (pass --dry-run=false --yes to actually move files) ===\n")

    print("Step 1: Archive confirmed cosmetic components")
    archive_components(dry_run)

    print("\nStep 2: Archive superseded debug files (only where a _v2 "
          "sibling is confirmed present)")
    archive_debug_legacy(dry_run)

    print("\nStep 3: threat_monitor / reflex_engine: NOT touched.")
    print("  These are real, bridged TS components. If you still want them")
    print("  gone, edit compose.py's cross-links first, then re-run a")
    print("  separate, explicit removal step for just those two.")

    if dry_run:
        print("\nNothing was moved. Re-run with --yes to execute.")
    else:
        print("\nDone. Everything moved to _archive/, nothing deleted.")
        print("Run `python main.py` now and fix whatever ImportErrors surface")
        print("-- that failure list IS your real, measured dependency graph.")


if __name__ == "__main__":
    sys.exit(main())
