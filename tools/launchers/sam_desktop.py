"""Native Windows desktop application wrapper for SAM (pywebview + pystray)."""
from __future__ import annotations

import functools
import http.server
import os
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.request import urlopen

def _resolve_root() -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    env_root = os.environ.get("SAM_ROOT", "").strip()
    if env_root and (Path(env_root) / "sam.py").is_file():
        return Path(env_root)
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "sam.py").is_file():
        return candidate
    cwd = Path.cwd()
    if (cwd / "sam.py").is_file():
        return cwd
    return candidate


ROOT = _resolve_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LAUNCHER_DIR = ROOT / "tools" / "launchers"
if LAUNCHER_DIR.is_dir() and str(LAUNCHER_DIR) not in sys.path:
    sys.path.insert(0, str(LAUNCHER_DIR))

from config.app_paths import bundle_root, data_root  # noqa: E402

BUNDLE_ROOT = bundle_root()
DATA_ROOT = data_root()
LOG_DIR = DATA_ROOT / "data" / "logs"

FRONTEND_PORT = int(os.environ.get("SAM_FRONTEND_PORT", "5173"))
PORT = int(os.environ.get("SAM_PORT", "8899"))
SESSION_AGENT_PORT = int(os.environ.get("SAM_SESSION_AGENT_PORT", "8901"))


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.35):
            return True
    except OSError:
        return False


def _ollama_tags() -> dict | None:
    try:
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=1.5) as resp:
            import json
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


if not getattr(sys, "frozen", False):
    from start_sam import (
        available,
        console_process,
        legacy_settings,
        stop_tree,
    )
else:
    available = _port_open
    def legacy_settings() -> dict[str, str]:
        return {}
    def console_process(title: str, log_name: str, cmd: list[str], env: dict[str, str]):  # noqa: ARG001
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = (LOG_DIR / log_name).open("a", encoding="utf-8")
        return subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    def stop_tree(proc: subprocess.Popen) -> None:
        try:
            proc.terminate()
            proc.wait(timeout=4)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


ICON_PNG = BUNDLE_ROOT / "packaging" / "sam_icon.png"
ICON_ICO = BUNDLE_ROOT / "packaging" / "sam_icon.ico"
ORB_PNG = BUNDLE_ROOT / "packaging" / "sam_orb.png"
DIST_DIR = BUNDLE_ROOT / "frontend" / "dist"


class _QuietSPAHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class _ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _start_static_frontend(port: int) -> _ReusableTCPServer | None:
    if not (DIST_DIR / "index.html").is_file():
        return None
    handler = functools.partial(_QuietSPAHandler, directory=str(DIST_DIR))
    server = _ReusableTCPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, name="sam-static-ui", daemon=True)
    thread.start()
    return server


def _wait_port(port: int, timeout_s: float = 45.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if available(port):
            return True
        time.sleep(0.2)
    return False


def _wait_ollama_ready(timeout_s: float = 45.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _ollama_tags() is not None:
            return True
        time.sleep(0.3)
    return False


def _start_inprocess_auth_server() -> http.server.HTTPServer | None:
    try:
        from frontend.auth_server import AuthHandler
        srv = http.server.HTTPServer(("127.0.0.1", 3001), AuthHandler)
        threading.Thread(target=srv.serve_forever, name="sam-auth-server", daemon=True).start()
        return srv
    except Exception:
        return None


def _start_inprocess_backend() -> dict[str, object]:
    import asyncio
    stop_holder: dict[str, object] = {}

    def _run_loop() -> None:
        async def _runner() -> None:
            from runtime.ui_bridge.server import serve
            from runtime.voice.engines import LocalSpeechEngine
            task = asyncio.create_task(
                serve(
                    host="127.0.0.1",
                    port=PORT,
                    application_root=BUNDLE_ROOT,
                    speech_engine=LocalSpeechEngine(),
                    wake_word="hey sam",
                )
            )
            stop_holder["loop"] = asyncio.get_running_loop()
            stop_holder["task"] = task
            try:
                await task
            except asyncio.CancelledError:
                pass
        try:
            asyncio.run(_runner())
        except Exception:
            pass

    t = threading.Thread(target=_run_loop, name="sam-backend-loop", daemon=True)
    t.start()
    stop_holder["thread"] = t
    return stop_holder


def _boot_services() -> dict[str, object]:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    os.chdir(DATA_ROOT)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["OLLAMA_NO_CLOUD"] = "1"
    os.environ.setdefault("SAM_CORE_MINIMAL", "1")
    for key, value in legacy_settings().items():
        os.environ.setdefault(key, "qwen2.5:7b" if key == "SAM_LLM_MODEL" and value == "qwen2.5:3b" else value)
    os.environ.setdefault("SAM_LLM_BACKEND", "ollama")
    os.environ.setdefault("SAM_LLM_MODEL", "qwen2.5:7b")
    os.environ.setdefault("SAM_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    os.environ.setdefault("SAM_LLM_API_KEY", "none")

    procs: dict[str, object] = {}

    if os.environ["SAM_LLM_BACKEND"].lower() == "ollama" and shutil.which("ollama"):
        if _ollama_tags() is None:
            procs["ollama"] = console_process("Ollama", "ollama-launcher.log", ["ollama", "serve"], os.environ.copy())
        _wait_ollama_ready(35.0)

    if getattr(sys, "frozen", False) or os.environ.get("SAM_INPROCESS") == "1":
        if not available(PORT):
            procs["inprocess_backend"] = _start_inprocess_backend()
            _wait_port(PORT, 60.0)
        if not available(3001):
            auth_srv = _start_inprocess_auth_server()
            if auth_srv is not None:
                procs["inprocess_auth"] = auth_srv
        if not available(FRONTEND_PORT):
            static_srv = _start_static_frontend(FRONTEND_PORT)
            if static_srv is not None:
                procs["static_ui"] = static_srv
        return procs

    py = sys.executable
    if not available(SESSION_AGENT_PORT):
        procs["session_agent"] = console_process(
            "SAM Session Agent",
            "sam-session-agent.log",
            [py, "-u", "-m", "runtime.session_agent.agent"],
            os.environ.copy(),
        )
        _wait_port(SESSION_AGENT_PORT, 15.0)

    if not available(PORT):
        procs["backend"] = console_process(
            "SAM Backend",
            "sam-backend.log",
            [
                py, "-u", str(ROOT / "sam.py"), "--web", "--host", "auto",
                "--port", str(PORT), "--voice-engine", "local",
                "--server-mic-mode", "wake_word",
            ],
            os.environ.copy(),
        )
        _wait_port(PORT, 60.0)

    if not available(3001):
        procs["auth_bridge"] = console_process(
            "SAM Browser Auth",
            "sam-browser-auth.log",
            [py, "-u", str(ROOT / "frontend" / "auth_server.py")],
            os.environ.copy(),
        )
        _wait_port(3001, 15.0)

    if not available(FRONTEND_PORT):
        static_srv = _start_static_frontend(FRONTEND_PORT)
        if static_srv is not None:
            procs["static_ui"] = static_srv
        else:
            npm = shutil.which("npm.cmd") or shutil.which("npm")
            if npm:
                procs["browser_ui"] = console_process(
                    "SAM Browser UI",
                    "sam-browser.log",
                    [npm, "--prefix", str(ROOT / "frontend"), "run", "dev", "--", "--host", "127.0.0.1"],
                    os.environ.copy(),
                )
                _wait_port(FRONTEND_PORT, 30.0)

    return procs


def _shutdown_services(procs: dict[str, object]) -> None:
    for srv_key in ("static_ui", "inprocess_auth"):
        srv = procs.pop(srv_key, None)
        if srv is not None:
            try:
                srv.shutdown()  # type: ignore[attr-defined]
                srv.server_close()  # type: ignore[attr-defined]
            except Exception:
                pass
    inproc_be = procs.pop("inprocess_backend", None)
    if isinstance(inproc_be, dict):
        loop = inproc_be.get("loop")
        task = inproc_be.get("task")
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)  # type: ignore[attr-defined]
            except Exception:
                pass
        t = inproc_be.get("thread")
        if isinstance(t, threading.Thread):
            t.join(timeout=6.0)
    for key in ("browser_ui", "auth_bridge", "backend", "session_agent", "ollama"):
        proc = procs.get(key)
        if isinstance(proc, subprocess.Popen):
            stop_tree(proc)


def _acquire_single_instance_mutex() -> tuple[bool, object | None]:
    if os.name != "nt":
        return True, None
    try:
        import ctypes
        handle = ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\SAM_Companion_SingleInstance")
        last_err = ctypes.windll.kernel32.GetLastError()
        if last_err == 183:  # ERROR_ALREADY_EXISTS
            return False, handle
        return True, handle
    except Exception:
        return True, None


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in {"--diagnostic", "--headless", "--brain-test", "--web"}:
        from sam import main as sam_cli_main
        return sam_cli_main(sys.argv[1:])

    acquired, _mutex_handle = _acquire_single_instance_mutex()
    if not acquired:
        if os.name == "nt":
            try:
                import ctypes
                ctypes.windll.user32.MessageBoxW(
                    None,
                    "SAM is already running. Check your system tray or press Ctrl+Shift+Space.",
                    "SAM Companion",
                    0x40,
                )
            except Exception:
                pass
        return 0

    import webview  # type: ignore

    procs: dict[str, object] = {}
    quitting = threading.Event()
    window_holder: dict[str, object] = {}

    def _boot_bg() -> None:
        nonlocal procs
        procs = _boot_services()
        win = window_holder.get("win")
        if win is not None:
            try:
                win.load_url(f"http://127.0.0.1:{FRONTEND_PORT}/")  # type: ignore[attr-defined]
            except Exception:
                pass

    loading_html = """<!doctype html><html><body style="margin:0;background:#141413;color:#ecebe4;font-family:Segoe UI,sans-serif;display:flex;align-items:center;justify-content:center;height:100vh;flex-direction:column;gap:14px;">
    <div style="width:44px;height:44px;border-radius:50%;border:3px solid rgba(217,138,95,0.22);border-top-color:#d98a5f;animation:spin 0.9s linear infinite;"></div>
    <div style="font-size:14px;letter-spacing:0.12em;color:#d98a5f;">STARTING SAM…</div>
    <style>@keyframes spin{to{transform:rotate(360deg)}}</style></body></html>"""

    orb_holder: dict[str, object] = {}

    class _SamDesktopApi:
        def toggle_fullscreen(self) -> None:
            try:
                win.toggle_fullscreen()
            except Exception:
                pass

        def show_main(self) -> None:
            try:
                win.show()
                win.restore()
            except Exception:
                pass

        def toggle_main(self) -> None:
            try:
                if visible_state["visible"]:
                    win.hide()
                    visible_state["visible"] = False
                else:
                    win.show()
                    win.restore()
                    visible_state["visible"] = True
            except Exception:
                pass

        def open_chat(self) -> None:
            self.show_main()
            visible_state["visible"] = True
            try:
                win.evaluate_js("window.dispatchEvent(new KeyboardEvent('keydown', { key: 'c', altKey: true }))")
            except Exception:
                pass

        def open_view(self, view_name: str) -> None:
            self.show_main()
            visible_state["visible"] = True
            try:
                win.evaluate_js(f"window.__samSelectView && window.__samSelectView({view_name!r})")
            except Exception:
                pass

        def move_orb(self, x: int, y: int) -> None:
            ow = orb_holder.get("orb")
            if ow is not None:
                try:
                    ow.move(int(x), int(y))  # type: ignore[attr-defined]
                except Exception:
                    pass

    api = _SamDesktopApi()

    win = webview.create_window(
        "SAM — Personal AI Companion",
        html=loading_html,
        width=1360,
        height=860,
        min_size=(960, 640),
        resizable=True,
        background_color="#141413",
        js_api=api,
    )
    window_holder["win"] = win

    orb_img_uri = ""
    if ORB_PNG.is_file():
        import base64
        orb_b64 = base64.b64encode(ORB_PNG.read_bytes()).decode("ascii")
        orb_img_uri = f"data:image/png;base64,{orb_b64}"

    orb_inner_html = (
        f'<img src="{orb_img_uri}" alt="SAM" style="width:100%;height:100%;border-radius:50%;display:block;pointer-events:none;" />'
        if orb_img_uri else "SAM"
    )

    orb_html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
    html,body{{margin:0;padding:0;width:100%;height:100%;background:transparent;overflow:hidden;user-select:none;font-family:Segoe UI,sans-serif;}}
    .stage{{position:relative;width:220px;height:220px;display:flex;align-items:center;justify-content:center;}}
    .orb{{width:58px;height:58px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#e8a27a,#c97448 58%,#1d1d1b 100%);border:1.5px solid rgba(217,138,95,0.55);box-shadow:0 8px 24px rgba(0,0,0,0.55),0 0 20px rgba(217,138,95,0.42);color:#ecebe4;font-weight:700;font-size:12px;letter-spacing:.08em;display:flex;align-items:center;justify-content:center;cursor:grab;z-index:5;transition:transform .16s ease, box-shadow .16s ease;overflow:hidden;}}
    .orb:hover{{box-shadow:0 10px 28px rgba(0,0,0,0.6),0 0 26px rgba(217,138,95,0.65);}}
    .orb:active{{cursor:grabbing;transform:scale(0.94);}}
    .bubble{{position:absolute;width:46px;height:46px;border-radius:50%;background:#1d1d1b;border:1px solid rgba(217,138,95,0.48);color:#ecebe4;font-size:10px;font-weight:600;display:flex;align-items:center;justify-content:center;cursor:pointer;opacity:0;pointer-events:none;transform:translate(0,0) scale(0.5);transition:all .2s cubic-bezier(.22,1,.36,1);box-shadow:0 6px 16px rgba(0,0,0,0.45);}}
    .bubble:hover{{background:#2b2b27;border-color:#d98a5f;color:#d98a5f;}}
    .stage.open .bubble{{opacity:1;pointer-events:auto;}}
    .stage.open .b1{{transform:translate(0,-76px) scale(1);}}
    .stage.open .b2{{transform:translate(-70px,-26px) scale(1);}}
    .stage.open .b3{{transform:translate(70px,-26px) scale(1);}}
    .stage.open .b4{{transform:translate(-48px,60px) scale(1);}}
    .stage.open .b5{{transform:translate(48px,60px) scale(1);}}
    </style></head><body>
    <div class="stage" id="stage">
      <button class="bubble b1" onclick="act('chat')" title="Toggle Chat (Alt+C)">Chat</button>
      <button class="bubble b2" onclick="act('core')" title="Neural Core">Core</button>
      <button class="bubble b3" onclick="act('tasks')" title="Tasks">Tasks</button>
      <button class="bubble b4" onclick="act('conn')" title="Connections">Links</button>
      <button class="bubble b5" onclick="act('toggle')" title="Show/Hide SAM">Show</button>
      <div class="orb" id="orb" title="Click for shortcuts · Drag to move">{orb_inner_html}</div>
    </div>
    <script>
    const orb=document.getElementById('orb'), stage=document.getElementById('stage');
    let down=false, moved=false, sx=0, sy=0, wx=0, wy=0;
    orb.addEventListener('pointerdown', (e)=>{{
      down=true; moved=false; sx=e.screenX; sy=e.screenY;
      wx=window.screenX; wy=window.screenY;
      orb.setPointerCapture(e.pointerId);
    }});
    orb.addEventListener('pointermove', (e)=>{{
      if(!down) return;
      const dx=e.screenX-sx, dy=e.screenY-sy;
      if(Math.abs(dx)>4 || Math.abs(dy)>4) moved=true;
      if(moved && window.pywebview?.api?.move_orb){{
        window.pywebview.api.move_orb(wx+dx, wy+dy);
      }}
    }});
    orb.addEventListener('pointerup', (e)=>{{
      if(!down) return;
      down=false;
      if(!moved) stage.classList.toggle('open');
    }});
    function act(k){{
      stage.classList.remove('open');
      const a=window.pywebview?.api;
      if(!a) return;
      if(k==='chat') a.open_chat();
      else if(k==='core') a.open_view('overview');
      else if(k==='tasks') a.open_view('tasks');
      else if(k==='conn') a.open_view('connections');
      else if(k==='toggle') a.toggle_main();
    }}
    </script></body></html>"""

    try:
        import ctypes
        sw = int(ctypes.windll.user32.GetSystemMetrics(0))
        sh = int(ctypes.windll.user32.GetSystemMetrics(1))
        ox, oy = max(20, sw - 240), max(20, sh - 270)
    except Exception:
        ox, oy = 1000, 600

    try:
        orb_win = webview.create_window(
            "SAM Orb",
            html=orb_html,
            width=220,
            height=220,
            x=ox,
            y=oy,
            frameless=True,
            transparent=True,
            on_top=True,
            resizable=False,
            js_api=api,
        )
        orb_holder["orb"] = orb_win
    except Exception:
        orb_win = None

    def _on_closing() -> bool:
        if quitting.is_set():
            return True
        # Minimize to system tray instead of killing SAM on window close
        try:
            win.hide()
            return False
        except Exception:
            return True

    win.events.closing += _on_closing

    tray_holder: dict[str, object] = {}

    def _start_tray() -> None:
        try:
            import pystray  # type: ignore
            from PIL import Image  # type: ignore

            img = Image.open(ICON_PNG) if ICON_PNG.is_file() else Image.new("RGBA", (64, 64), (34, 211, 238, 255))

            def _show(icon, item) -> None:  # noqa: ARG001
                try:
                    win.show()
                    win.restore()
                except Exception:
                    pass

            def _hide(icon, item) -> None:  # noqa: ARG001
                try:
                    win.hide()
                except Exception:
                    pass

            def _quit(icon, item) -> None:  # noqa: ARG001
                quitting.set()
                try:
                    icon.stop()
                except Exception:
                    pass
                try:
                    ow = orb_holder.get("orb")
                    if ow is not None:
                        ow.destroy()  # type: ignore[attr-defined]
                except Exception:
                    pass
                try:
                    win.destroy()
                except Exception:
                    pass

            menu = pystray.Menu(
                pystray.MenuItem("Open SAM", _show, default=True),
                pystray.MenuItem("Hide to Tray", _hide),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Quit SAM", _quit),
            )
            tray = pystray.Icon("SAM", img, "SAM — Personal AI Companion", menu)
            tray_holder["tray"] = tray
            tray.run()
        except Exception:
            pass

    threading.Thread(target=_boot_bg, name="sam-desktop-boot", daemon=True).start()
    threading.Thread(target=_start_tray, name="sam-tray", daemon=True).start()

    visible_state = {"visible": True}

    def _hotkey_loop() -> None:
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            MOD_CONTROL = 0x0002
            MOD_SHIFT = 0x0004
            VK_SPACE = 0x20
            WM_HOTKEY = 0x0312
            if not user32.RegisterHotKey(None, 1, MOD_CONTROL | MOD_SHIFT, VK_SPACE):
                return
            msg = wintypes.MSG()
            try:
                while not quitting.is_set() and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
                    if msg.message == WM_HOTKEY:
                        try:
                            if visible_state["visible"]:
                                win.hide()
                                visible_state["visible"] = False
                            else:
                                win.show()
                                win.restore()
                                visible_state["visible"] = True
                        except Exception:
                            pass
            finally:
                user32.UnregisterHotKey(None, 1)
        except Exception:
            pass

    threading.Thread(target=_hotkey_loop, name="sam-hotkey", daemon=True).start()

    try:
        icon_arg = str(ICON_ICO) if ICON_ICO.is_file() else None
        webview.start(icon=icon_arg)
    finally:
        quitting.set()
        tray = tray_holder.get("tray")
        if tray is not None:
            try:
                tray.stop()  # type: ignore[attr-defined]
            except Exception:
                pass
        _shutdown_services(procs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
