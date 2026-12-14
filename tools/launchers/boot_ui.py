"""Animated terminal boot sequence and status UI for SAM (zero external deps)."""
from __future__ import annotations

import ctypes
import os
import sys
import time
from typing import Callable

_IS_TTY = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def enable_ansi() -> bool:
    """Enable ANSI/VT100 escape sequences on Windows 10+ consoles."""
    if not _IS_TTY:
        return False
    if os.name != "nt":
        return True
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
            return True
    except Exception:
        pass
    return False


_ANSI_OK = enable_ansi()

# Palette (24-bit / 256-safe cyan-indigo-emerald)
RESET = "\033[0m" if _ANSI_OK else ""
BOLD = "\033[1m" if _ANSI_OK else ""
DIM = "\033[2m" if _ANSI_OK else ""
CYAN = "\033[38;5;45m" if _ANSI_OK else ""
SKY = "\033[38;5;39m" if _ANSI_OK else ""
INDIGO = "\033[38;5;99m" if _ANSI_OK else ""
EMERALD = "\033[38;5;48m" if _ANSI_OK else ""
AMBER = "\033[38;5;214m" if _ANSI_OK else ""
RED = "\033[38;5;203m" if _ANSI_OK else ""
SLATE = "\033[38;5;244m" if _ANSI_OK else ""

_BANNER_LINES = [
    ("  ███████╗ █████╗ ███╗   ███╗", "  SYNTHETIC AUTONOMOUS MIND"),
    ("  ██╔════╝██╔══██╗████╗ ████║", "  ─────────────────────────"),
    ("  ███████╗███████║██╔████╔██║", "  LOCAL-FIRST NEURAL OS"),
    ("  ╚════██║██╔══██║██║╚██╔╝██║", "  OLLAMA · VISION · VOICE"),
    ("  ███████║██║  ██║██║ ╚═╝ ██║", "  DPAPI ENCRYPTED VAULT"),
    ("  ╚══════╝╚═╝  ╚═╝╚═╝     ╚═╝", ""),
]

_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏") if _ANSI_OK else ("-", "\\", "|", "/")


def print_boot_banner(*, subtitle: str = "", animate: bool = True) -> None:
    """Render SAM's animated cyan-indigo neural banner."""
    colors = (CYAN, CYAN, SKY, SKY, INDIGO, INDIGO)
    print("")
    for idx, (art, meta) in enumerate(_BANNER_LINES):
        c = colors[idx % len(colors)]
        meta_str = f"   {SLATE}{meta}{RESET}" if meta else ""
        print(f"{c}{BOLD}{art}{RESET}{meta_str}", flush=True)
        if animate and _ANSI_OK:
            time.sleep(0.045)

    if subtitle:
        print(f"  {DIM}{subtitle}{RESET}", flush=True)
    print(f"  {SLATE}{'─' * 56}{RESET}", flush=True)


def log_step(label: str, detail: str = "", status: str = "ok") -> None:
    """Print a crisp single-line status badge."""
    if status == "ok":
        badge = f"{EMERALD}✓{RESET}"
    elif status == "warn":
        badge = f"{AMBER}!{RESET}"
    elif status == "err":
        badge = f"{RED}✗{RESET}"
    else:
        badge = f"{CYAN}•{RESET}"
    extra = f" {SLATE}({detail}){RESET}" if detail else ""
    print(f"  {badge} {label}{extra}", flush=True)


def run_with_spinner(
    label: str,
    check_fn: Callable[[], str | None],
    *,
    timeout_s: float = 60.0,
    poll_s: float = 0.25,
) -> bool:
    """Animate an inline spinner + elapsed bar until check_fn returns 'ok' or 'fail' (or None to keep waiting)."""
    start = time.monotonic()
    frame = 0
    if not _ANSI_OK:
        print(f"  [..] {label}...", flush=True)

    while True:
        elapsed = time.monotonic() - start
        status = check_fn()
        if status == "ok":
            if _ANSI_OK:
                sys.stdout.write(f"\r\033[2K  {EMERALD}✓{RESET} {label} {SLATE}({elapsed:.1f}s){RESET}\n")
                sys.stdout.flush()
            else:
                print(f"  [OK] {label} ({elapsed:.1f}s)", flush=True)
            return True
        if status == "fail" or elapsed >= timeout_s:
            if _ANSI_OK:
                sys.stdout.write(f"\r\033[2K  {RED}✗{RESET} {label} {SLATE}(timed out / failed after {elapsed:.1f}s){RESET}\n")
                sys.stdout.flush()
            else:
                print(f"  [ERR] {label} (failed after {elapsed:.1f}s)", flush=True)
            return False

        if _ANSI_OK:
            spin = _SPINNER_FRAMES[frame % len(_SPINNER_FRAMES)]
            pct = min(1.0, elapsed / max(1.0, timeout_s))
            bar_w = 14
            filled = int(pct * bar_w)
            bar = f"{CYAN}{'━' * filled}{SLATE}{'─' * (bar_w - filled)}{RESET}"
            sys.stdout.write(f"\r  {CYAN}{spin}{RESET} {label} [{bar}] {SLATE}{elapsed:.0f}s{RESET}")
            sys.stdout.flush()
            frame += 1
        time.sleep(poll_s)


def print_ready_box(url: str, ws_port: int, model: str, vision_model: str | None) -> None:
    """Render a clean online summary card when SAM is live."""
    print(f"  {SLATE}{'─' * 56}{RESET}")
    print(f"  {EMERALD}{BOLD}SAM COMMAND CENTER ONLINE{RESET}")
    print(f"  {SLATE}Interface :{RESET} {CYAN}{url}{RESET}")
    print(f"  {SLATE}WebSocket :{RESET} {SKY}ws://127.0.0.1:{ws_port}{RESET}")
    print(f"  {SLATE}Chat LLM  :{RESET} {BOLD}{model}{RESET}")
    if vision_model:
        print(f"  {SLATE}Vision    :{RESET} {BOLD}{vision_model}{RESET}")
    print(f"  {SLATE}{'─' * 56}{RESET}\n", flush=True)
