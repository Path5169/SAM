"""Launch SAM with bounded checks and visible errors (Windows entry point)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen
import webbrowser

from boot_ui import log_step, print_boot_banner, print_ready_box, run_with_spinner

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "data" / "logs"
OLLAMA_URL = "http://127.0.0.1:11434"
PORT = 8899
FRONTEND_PORT = 5173
SESSION_AGENT_PORT = 8901


def ask(message: str) -> bool:
    try:
        return input(f"{message} [y/N]: ").strip().lower() == "y"
    except EOFError:
        return False


def show_log(path: Path) -> None:
    if path.exists():
        print(f"Last lines of {path}:")
        print("\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]))


def ollama_tags() -> dict | None:
    try:
        with urlopen(OLLAMA_URL + "/api/tags", timeout=2) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def legacy_settings() -> dict[str, str]:
    """Import model choices from the old launcher without running batch code."""
    path = ROOT / "sam_llm_config.bat"
    result = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            line = line.strip()
            if line.lower().startswith("set "):
                key, separator, value = line[4:].strip().strip('"').partition("=")
                if separator and key in {"SAM_LLM_BACKEND", "SAM_LLM_MODEL", "SAM_LLM_BASE_URL"}:
                    result[key] = value.strip().strip('"')
    return result


def wait_ollama(process: subprocess.Popen | None) -> bool:
    def _check() -> str | None:
        if ollama_tags() is not None:
            return "ok"
        if process is not None and process.poll() is not None:
            return "fail"
        return None

    ok = run_with_spinner("Connecting to Ollama inference daemon", _check, timeout_s=90.0, poll_s=0.35)
    if not ok:
        if process is not None and process.poll() is not None:
            print(f"[ERROR] Ollama exited: {process.returncode}")
        else:
            print("[ERROR] Ollama did not become ready after 90 seconds.")
        show_log(LOG_DIR / "ollama-launcher.log")
    return ok


def available(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def wait_session_agent(process: subprocess.Popen) -> bool:
    """Wait for the authenticated interactive-session boundary to bind."""
    def _check() -> str | None:
        if process.poll() is not None:
            return "fail"
        return "ok" if available(SESSION_AGENT_PORT) else None

    ok = run_with_spinner("Starting Windows interactive session agent", _check, timeout_s=15.0, poll_s=0.25)
    if not ok:
        if process.poll() is not None:
            print(f"[ERROR] Session agent exited: {process.returncode}")
        else:
            print("[ERROR] Session agent did not open its authenticated loopback port.")
    return ok


def wait_backend(process: subprocess.Popen) -> bool:
    def _check() -> str | None:
        if process.poll() is not None:
            return "fail"
        if available(PORT):
            probe = subprocess.run(
                [sys.executable, "tools/diagnostics/wait_for_backend.py", str(PORT), "25"],
                cwd=ROOT, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return "ok" if probe.returncode == 0 else "fail"
        return None

    ok = run_with_spinner("Booting SAM Cognitive Core & WebSocket bridge", _check, timeout_s=100.0, poll_s=0.4)
    if not ok:
        if process.poll() is not None:
            print(f"[ERROR] SAM backend exited: {process.returncode}")
        else:
            print("[ERROR] SAM backend did not open its port.")
        show_log(LOG_DIR / "sam-backend.log")
    return ok


def wait_frontend(process: subprocess.Popen) -> bool:
    """Wait for Vite to bind before opening the user's browser."""
    url = f"http://127.0.0.1:{FRONTEND_PORT}/"

    def _check() -> str | None:
        if process.poll() is not None:
            return "fail"
        try:
            with urlopen(url, timeout=1):
                return "ok"
        except OSError:
            return None

    ok = run_with_spinner("Starting SAM Command Center UI", _check, timeout_s=30.0, poll_s=0.3)
    if not ok:
        if process.poll() is not None:
            print(f"[ERROR] Browser UI exited: {process.returncode}")
        else:
            print("[ERROR] Browser UI did not open its local port.")
        show_log(LOG_DIR / "sam-browser.log")
    return ok


def wait_auth_bridge(process: subprocess.Popen) -> bool:
    """Confirm the loopback-only auth bridge is ready for the browser client."""
    def _check() -> str | None:
        if process.poll() is not None:
            return "fail"
        return "ok" if available(3001) else None

    ok = run_with_spinner("Starting loopback auth bridge", _check, timeout_s=15.0, poll_s=0.25)
    if not ok:
        if process.poll() is not None:
            print(f"[ERROR] Browser auth bridge exited: {process.returncode}")
        else:
            print("[ERROR] Browser auth bridge did not open its local port.")
        show_log(LOG_DIR / "sam-browser-auth.log")
    return ok


_CHILD_LOG_FILES: list[object] = []


def console_process(label: str, log: str, command: list[str], env: dict) -> subprocess.Popen:
    """Run child service silently in the background (logs to data/logs/<log>)."""
    if os.environ.get("SAM_SHOW_CHILD_CONSOLES", "").strip() in {"1", "true", "True"}:
        return subprocess.Popen(
            [sys.executable, "-u", "tools/launchers/console_child.py", label, log, *command],
            cwd=ROOT, env={**env, "PYTHONIOENCODING": "utf-8"},
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / log
    fh = log_path.open("a", encoding="utf-8", errors="replace")
    _CHILD_LOG_FILES.append(fh)
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
    return subprocess.Popen(
        command,
        cwd=ROOT,
        env={**env, "PYTHONIOENCODING": "utf-8"},
        stdin=subprocess.DEVNULL,
        stdout=fh,
        stderr=subprocess.STDOUT,
        creationflags=creation_flags,
    )


def guided_setup() -> bool:
    if "--guided" not in sys.argv:
        return False
    print("Setup: [1] Quick launch  [2] Guided capability setup")
    try:
        return input("Choose 1 or 2 [1]: ").strip() == "2"
    except EOFError:
        return False


def optional_pip(label: str, module: str, package: str, guided: bool) -> None:
    if importlib.util.find_spec(module) is not None:
        print(f"{label}: ready")
    elif guided and ask(f"{label} is missing. Install {package} now?"):
        code = subprocess.run([sys.executable, "-m", "pip", "install", package],
                              cwd=ROOT, check=False).returncode
        print(f"{label}: {'installed' if code == 0 else 'installation failed'}")
    else:
        print(f"{label}: unavailable (skipped)")


def configure_ffmpeg(guided: bool) -> None:
    if shutil.which("ffmpeg"):
        print("Media rendering: ready")
        return
    local = ROOT / "data" / "tools" / "ffmpeg.exe"
    if local.is_file():
        os.environ["PATH"] = str(local.parent) + os.pathsep + os.environ.get("PATH", "")
        print("Media rendering: ready")
        return
    if not guided or not ask("Media rendering needs FFmpeg. Install local FFmpeg now?"):
        print("Media rendering: unavailable (skipped)")
        return
    optional_pip("FFmpeg package", "imageio_ffmpeg", "imageio-ffmpeg>=0.5.1", True)
    try:
        import imageio_ffmpeg
        source = Path(imageio_ffmpeg.get_ffmpeg_exe())
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, local)
        os.environ["PATH"] = str(local.parent) + os.pathsep + os.environ.get("PATH", "")
        print("Media rendering: ready")
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"Media rendering: setup failed ({exc})")


def stop_tree(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        process.terminate()


def main() -> int:
    os.chdir(ROOT)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["OLLAMA_NO_CLOUD"] = "1"
    # Reliability-first production profile. Advanced delegation, generated
    # tool authoring and multi-phase autonomy stay out of the critical boot
    # path until the basic tool loop is proven stable.
    os.environ.setdefault("SAM_CORE_MINIMAL", "1")
    print_boot_banner(subtitle=f"Python {sys.version.split()[0]} · Windows Local Runtime")
    # Allow newer Python versions (e.g., 3.14) while keeping the original warning for very old versions.
    if sys.version_info.major != 3 or sys.version_info.minor < 10:
        print("[ERROR] SAM requires Python 3.10 or newer.")
        return 1
    required = ("websockets", "faster_whisper", "pyttsx3", "pygame",
                "sounddevice", "pyautogui", "pyperclip", "psutil", "mss", "PIL")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        log_step("Installing missing desktop packages", ", ".join(missing), status="warn")
        if subprocess.run([sys.executable, "-m", "pip", "install", "-r",
                           "requirements.txt"], cwd=ROOT, check=False).returncode:
            return 1
    for key, value in legacy_settings().items():
        os.environ.setdefault(key, "qwen2.5:7b" if key == "SAM_LLM_MODEL" and value == "qwen2.5:3b" else value)
    os.environ.setdefault("SAM_LLM_BACKEND", "ollama")
    os.environ.setdefault("SAM_LLM_MODEL", "qwen2.5:7b")
    os.environ.setdefault("SAM_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    os.environ.setdefault("SAM_LLM_API_KEY", "none")
    guided = guided_setup()
    log_step("Primary chat model", os.environ["SAM_LLM_MODEL"])

    ollama_process = None
    ollama_log = None
    backend = None
    session_agent = None
    backend_log = None
    auth_bridge = None
    browser_ui = None
    try:
        if os.environ["SAM_LLM_BACKEND"].lower() == "ollama":
            if not shutil.which("ollama"):
                print("[ERROR] Ollama is not on PATH.")
                return 1
            if ollama_tags() is None:
                print("Starting Ollama...", flush=True)
                ollama_process = console_process("Ollama", "ollama-launcher.log",
                                                 ["ollama", "serve"], os.environ.copy())
            if not wait_ollama(ollama_process):
                return 1
            installed_models = (ollama_tags() or {}).get("models", [])
            names = {item.get("name") for item in installed_models}
            from installed_models import pick_installed_model
            chat = os.environ["SAM_LLM_MODEL"]
            if chat not in names:
                log_step(f"Downloading chat model {chat}", "ollama pull", status="warn")
                if subprocess.run(["ollama", "pull", chat], cwd=ROOT, check=False).returncode:
                    return 1
            configured_coder = os.environ.get("SAM_CODER_LLM_MODEL", "").strip()
            coder = configured_coder if configured_coder in names else pick_installed_model(installed_models, 'coding')
            if not coder and guided and ask("No installed coding model found. Download qwen2.5-coder:3b now?"):
                if subprocess.run(["ollama", "pull", "qwen2.5-coder:3b"], cwd=ROOT, check=False).returncode == 0:
                    coder = "qwen2.5-coder:3b"
            if coder:
                os.environ["SAM_CODER_LLM_MODEL"] = coder
                print("Coding model:", coder)
            else:
                os.environ.pop("SAM_CODER_LLM_MODEL", None)
                print("Coding model: chat model fallback (none installed)")
            configured_vision = os.environ.get("SAM_VISION_MODEL", "").strip()
            vision = configured_vision if configured_vision in names else pick_installed_model(installed_models, 'vision')
            if not vision and guided and ask("No installed vision model found. Download qwen2.5vl:3b now?"):
                if subprocess.run(["ollama", "pull", "qwen2.5vl:3b"], cwd=ROOT, check=False).returncode == 0:
                    vision = "qwen2.5vl:3b"
            if vision:
                os.environ["SAM_VISION_MODEL"] = vision
                print("Vision model:", vision)
            else:
                os.environ.pop("SAM_VISION_MODEL", None)
                print("Vision model: unavailable (none installed)")
        configure_ffmpeg(guided)
        optional_pip("YouTube transcripts", "youtube_transcript_api", "youtube-transcript-api", guided)
        optional_pip("Semantic memory", "sentence_transformers", "sentence-transformers", guided)
        if guided and importlib.util.find_spec("sentence_transformers") is not None:
            if ask("Download the semantic embedding model now? This may take time; SAM will wait before starting"):
                print("Downloading semantic embedding model; progress appears below...", flush=True)
                result = subprocess.run([sys.executable, "-c",
                    "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"],
                    cwd=ROOT, check=False)
                print("Embedding model:", "ready" if result.returncode == 0 else "download failed; keyword fallback")
        if available(PORT):
            print(f"[ERROR] Port {PORT} already in use. Close the older SAM process.")
            return 1
        print("Starting SAM interactive session agent...", flush=True)
        session_agent = console_process(
            "SAM Session Agent", "sam-session-agent.log",
            [sys.executable, "-u", "-m", "runtime.session_agent.agent"], os.environ.copy(),
        )
        if not wait_session_agent(session_agent):
            show_log(LOG_DIR / "sam-session-agent.log")
            return 1
        print("Starting SAM backend...", flush=True)
        backend = console_process(
            "SAM Backend", "sam-backend.log",
            # Keep loopback for the browser while also binding the discovered
            # private LAN/Tailscale interfaces. Never use 0.0.0.0 here.
            [sys.executable, "-u", "sam.py", "--web", "--host", "auto",
             "--port", str(PORT), "--voice-engine", "local",
             "--server-mic-mode", "wake_word"], os.environ.copy(),
        )
        if not wait_backend(backend):
            return 1
        print("SAM backend ready. Starting browser interface...", flush=True)
        frontend_dir = ROOT / "frontend"
        npm = shutil.which("npm.cmd") or shutil.which("npm")
        if npm is None:
            print("[ERROR] Node.js/npm is required for the SAM browser interface.")
            return 1
        if not (frontend_dir / "node_modules" / "vite").is_dir():
            print("Installing browser UI dependencies...", flush=True)
            if subprocess.run([npm, "install"], cwd=frontend_dir, check=False).returncode:
                print("[ERROR] Browser UI dependencies could not be installed.")
                return 1
        auth_bridge = console_process(
            "SAM Browser Auth", "sam-browser-auth.log",
            [sys.executable, "-u", "frontend/auth_server.py"], os.environ.copy(),
        )
        if not wait_auth_bridge(auth_bridge):
            return 1
        browser_ui = console_process(
            "SAM Browser UI", "sam-browser.log",
            [npm, "--prefix", "frontend", "run", "dev", "--", "--host", "127.0.0.1"],
            os.environ.copy(),
        )
        if not wait_frontend(browser_ui):
            return 1
        webbrowser.open(f"http://127.0.0.1:{FRONTEND_PORT}/")
        print_ready_box(
            f"http://127.0.0.1:{FRONTEND_PORT}/",
            PORT,
            os.environ["SAM_LLM_MODEL"],
            os.environ.get("SAM_VISION_MODEL"),
        )
        while browser_ui.poll() is None and backend.poll() is None:
            time.sleep(1)
        if backend.poll() is not None:
            print(f"[ERROR] SAM backend exited with code {backend.returncode}")
            show_log(LOG_DIR / "sam-backend.log")
            if browser_ui.poll() is None:
                stop_tree(browser_ui)
            return backend.returncode or 1
        print(f"SAM browser UI exited with code {browser_ui.returncode}")
        if browser_ui.returncode:
            show_log(LOG_DIR / "sam-browser.log")
        return browser_ui.returncode
    finally:
        if browser_ui is not None and browser_ui.poll() is None:
            stop_tree(browser_ui)
        if auth_bridge is not None and auth_bridge.poll() is None:
            stop_tree(auth_bridge)
        if backend is not None and backend.poll() is None:
            stop_tree(backend)
        if session_agent is not None and session_agent.poll() is None:
            stop_tree(session_agent)
        if backend_log:
            backend_log.close()
        if ollama_process is not None and ollama_process.poll() is None:
            stop_tree(ollama_process)
        if ollama_log:
            ollama_log.close()
        for fh in _CHILD_LOG_FILES:
            try:
                fh.close()
            except Exception:
                pass
        _CHILD_LOG_FILES.clear()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nSAM startup interrupted.")
        sys.exit(130)
    except Exception as exc:
        print(f"[ERROR] Launcher: {type(exc).__name__}: {exc}")
        sys.exit(1)
