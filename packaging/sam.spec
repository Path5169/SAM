# SAM PyInstaller one-folder build.
# Deliberately keeps user-installed plugins, models and large external
# runtimes outside the executable. The bundled plugins directory is a
# read-only/default plugin source; config.app_paths + plugin discovery also
# searches the writable per-user plugin directory in frozen mode.
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent

hiddenimports = collect_submodules('runtime') + collect_submodules('agent_system') + collect_submodules('brain') + collect_submodules('core')

# Dynamic plugin discovery loads plugin.py from disk, so the checked-in
# default plugin must be available beside the frozen application.
datas = [
    (str(ROOT / 'plugins'), 'plugins'),
]

# Keep only source/config assets required at runtime. Mutable data, models,
# logs, temp files and user-installed plugins are intentionally external.
for rel in ('docs', 'config'):
    src = ROOT / rel
    if src.exists():
        datas.append((str(src), rel))

block_cipher = None

a = Analysis(
    [str(ROOT / 'sam.py')],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tests', 'node_modules'],
    noarchive=False,
)

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='SAM',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    name='SAM',
)
