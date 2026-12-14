#!/usr/bin/env bash
# scripts/package_release.sh: build a clean, distributable release archive.
#
# This encodes the "release hygiene" step that used to be done by hand before
# packaging (see docs/architecture/AUTONOMY.md's history entry for the
# 2026-09-08 upgrade). Runtime state (databases, engineering-session logs,
# caches) belongs in a per-install data directory, not in a source
# distribution: shipping a maintainer's accumulated memory.db or
# .sam_engineering session history in a release archive is both dead weight
# and a data leak.
#
# Usage: scripts/package_release.sh <version> [output_dir]
#   e.g. scripts/package_release.sh v1.2.3 dist/

set -euo pipefail

VERSION="${1:?usage: package_release.sh <version> [output_dir]}"
OUT_DIR="${2:-dist}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE_DIR="$(mktemp -d)"
ARCHIVE_NAME="SAM-${VERSION}.zip"

cleanup() { rm -rf "$STAGE_DIR"; }
trap cleanup EXIT

echo "==> Staging release from ${REPO_ROOT}"
# Mirror the source tree with a plain copy, then prune. Deliberately not
# using rsync --exclude (not guaranteed present on every runner/OS): cp -a
# plus a find-based prune only needs coreutils, which is always available.
mkdir -p "${STAGE_DIR}/SAM"
cp -a "${REPO_ROOT}/." "${STAGE_DIR}/SAM/"

prune() { find "${STAGE_DIR}/SAM" -depth \( -name "$1" \) -exec rm -rf {} + ; }
prune '.git'
prune '.env'
prune '.github'
prune 'dist'
prune 'build'
prune '*.egg-info'
prune '__pycache__'
prune '*.pyc'
prune '*.pyo'
prune '.pytest_cache'
prune '.mypy_cache'
prune '.ruff_cache'
prune '.sam_engineering'
prune 'data'
prune 'reports'
prune 'sam_llm_config.bat'
prune '.env.*'
prune '*.db'
prune '*.db-wal'
prune '*.db-shm'
prune '*.log'
# Runtime state is never part of a source release.  Some of these files
# contain conversation history, learned responses, local audit trails, or
# machine-specific statistics rather than source/configuration.
prune 'experiences.jsonl'
prune 'learned_patterns.json'
prune 'domain_stats.json'
prune 'audit.jsonl'
prune 'hub_master.key'
prune 'hub_key.txt'
prune 'hub_url.txt'
prune 'paired_devices.json'

echo "==> Byte-compiling staged tree as a final correctness gate"
python3 -m compileall -q "${STAGE_DIR}/SAM"
# compileall itself just wrote fresh __pycache__/*.pyc as a side effect of
# checking syntax: that's not release content, so prune again before zipping.
prune '__pycache__'

echo "==> Verifying no excluded artifacts leaked through"
if find "${STAGE_DIR}/SAM" -name '__pycache__' -o -name '*.db' -o -name '.sam_engineering' | grep -q .; then
  echo "release hygiene check failed: forbidden artifacts present in staged tree" >&2
  find "${STAGE_DIR}/SAM" -name '__pycache__' -o -name '*.db' -o -name '.sam_engineering' >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
( cd "${STAGE_DIR}" && zip -rq "${ARCHIVE_NAME}" SAM )
mv "${STAGE_DIR}/${ARCHIVE_NAME}" "${OUT_DIR}/${ARCHIVE_NAME}"

echo "==> Wrote ${OUT_DIR}/${ARCHIVE_NAME}"
echo "==> Verifying runtime imports from the packaged archive"
python3 "${REPO_ROOT}/scripts/check_release_archive.py" "${OUT_DIR}/${ARCHIVE_NAME}"
