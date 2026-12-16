# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve().parents[1]

datas = []
for src_rel, dst_rel in (
    ("frontend/dist", "frontend/dist"),
    ("plugins", "plugins"),
    ("config", "config"),
    ("packaging/sam_icon.png", "packaging"),
    ("packaging/sam_icon.ico", "packaging"),
    ("packaging/sam_orb.png", "packaging"),
):
    src = ROOT / src_rel
    if src.exists():
        datas.append((str(src), dst_rel))

binaries = []
sam_native = ROOT / "sam_native.pyd"
if sam_native.is_file():
    binaries.append((str(sam_native), "."))

hiddenimports = [
    "pystray._win32",
    "webview.platforms.edgechromium",
    "websockets",
    "comtypes",
    "uiautomation",
    "pyautogui",
    "pyperclip",
    "mss",
    "psutil",
    "playwright.async_api",
    "qrcode",
    "PIL",
    "faster_whisper",
    "frontend.auth_server",
    "sam",
]
for pkg in (
    "runtime",
    "agent_system",
    "brain",
    "cognition",
    "autonomy",
    "integrations",
    "intelligence",
    "memory",
    "security",
    "config",
    "application",
    "hub",
    "plugin_system",
    "content_rights",
):
    if (ROOT / pkg).is_dir():
        hiddenimports += collect_submodules(pkg)

a = Analysis(
    [str(ROOT / "tools" / "launchers" / "sam_desktop.py")],
    pathex=[str(ROOT), str(ROOT / "tools" / "launchers")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tests", "experiments", "node_modules"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="SAM",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[str(ROOT / "packaging" / "sam_icon.ico")],
)
