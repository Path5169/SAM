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
    tray_holder: dict[str, object] = {}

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

        def set_orb_open(self, opened: bool, show_tip: bool = False) -> None:
            _apply_orb_region(bool(opened), bool(show_tip))

        def quit_sam(self) -> None:
            quitting.set()
            tray = tray_holder.get("tray")
            if tray is not None:
                try:
                    tray.stop()  # type: ignore[attr-defined]
                except Exception:
                    pass
            ow = orb_holder.get("orb")
            if ow is not None:
                try:
                    ow.destroy()  # type: ignore[attr-defined]
                except Exception:
                    pass
            try:
                win.destroy()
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
        f'<img class="orb-art" src="{orb_img_uri}" alt="SAM" />'
        if orb_img_uri else '<span class="orb-fallback">SAM</span>'
    )

    orb_html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
    html,body{{margin:0;padding:0;width:100%;height:100%;background:transparent;overflow:hidden;user-select:none;font-family:'Segoe UI Variable','Segoe UI',sans-serif;}}
    .stage{{position:relative;width:260px;height:260px;display:flex;align-items:center;justify-content:center;}}
    @keyframes orbSpin{{from{{transform:rotate(0deg);}}to{{transform:rotate(360deg);}}}}
    @keyframes ringCounterSpin{{from{{transform:rotate(360deg);}}to{{transform:rotate(0deg);}}}}
    @keyframes orbBreathe{{0%,100%{{box-shadow:0 0 14px rgba(217,138,95,0.42);}}50%{{box-shadow:0 0 24px rgba(217,138,95,0.72);}}}}
    @keyframes rippleOut{{0%{{transform:scale(0.85);opacity:0.75;}}100%{{transform:scale(1.9);opacity:0;}}}}
    .ring-outer{{position:absolute;width:72px;height:72px;border-radius:50%;border:1.5px dashed rgba(217,138,95,0.45);pointer-events:none;animation:ringCounterSpin 18s linear infinite;transition:transform .28s ease,border-color .28s ease;}}
    .stage.open .ring-outer{{transform:scale(1.16);border-color:rgba(217,138,95,0.85);animation-duration:8s;}}
    .ripple{{position:absolute;width:60px;height:60px;border-radius:50%;border:1.5px solid rgba(217,138,95,0.7);opacity:0;pointer-events:none;}}
    .stage.open .ripple{{animation:rippleOut .55s ease-out forwards;}}
    .orb{{position:relative;width:58px;height:58px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#e8a27a,#c97448 58%,#1d1d1b 100%);border:1.5px solid rgba(217,138,95,0.62);color:#ecebe4;font-weight:700;font-size:12px;letter-spacing:.08em;display:flex;align-items:center;justify-content:center;cursor:grab;z-index:5;overflow:hidden;animation:orbBreathe 3.4s ease-in-out infinite;transition:transform .22s cubic-bezier(.34,1.56,.64,1),border-color .2s ease;}}
    .orb:hover{{transform:scale(1.06);border-color:#f0b28a;}}
    .orb:active{{cursor:grabbing;transform:scale(0.93);}}
    .stage.open .orb{{transform:scale(1.07);border-color:#f0b28a;}}
    .orb-art{{width:100%;height:100%;border-radius:50%;display:block;pointer-events:none;animation:orbSpin 24s linear infinite;}}
    .stage.open .orb-art{{animation-duration:10s;}}
    .bubble{{position:absolute;width:50px;height:50px;border-radius:50%;background:rgba(25,25,23,0.95);border:1px solid rgba(217,138,95,0.45);color:#ecebe4;font-size:9.5px;font-weight:600;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px;cursor:pointer;opacity:0;pointer-events:none;transform:translate(0,0) scale(0.35);transition:transform .32s cubic-bezier(.34,1.56,.64,1),opacity .22s ease,background .15s ease,border-color .15s ease,color .15s ease,box-shadow .15s ease;box-shadow:0 8px 20px rgba(0,0,0,0.48);z-index:4;padding:0;}}
    .bubble svg{{width:15px;height:15px;stroke:currentColor;fill:none;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round;}}
    .bubble:hover{{background:#2c2b27;border-color:#f0b28a;color:#f0b28a;box-shadow:0 10px 24px rgba(0,0,0,0.6),0 0 14px rgba(217,138,95,0.35);z-index:6;}}
    .stage.open .bubble{{opacity:1;pointer-events:auto;}}
    .stage.open .b1{{transform:translate(0,-84px) scale(1);transition-delay:0ms;}}
    .stage.open .b2{{transform:translate(-74px,-42px) scale(1);transition-delay:30ms;}}
    .stage.open .b3{{transform:translate(74px,-42px) scale(1);transition-delay:60ms;}}
    .stage.open .b4{{transform:translate(-74px,42px) scale(1);transition-delay:90ms;}}
    .stage.open .b5{{transform:translate(74px,42px) scale(1);transition-delay:120ms;}}
    .stage.open .b6{{transform:translate(0,84px) scale(1);transition-delay:150ms;}}
    .stage.open .b1:hover{{transform:translate(0,-84px) scale(1.12);}}
    .stage.open .b2:hover{{transform:translate(-74px,-42px) scale(1.12);}}
    .stage.open .b3:hover{{transform:translate(74px,-42px) scale(1.12);}}
    .stage.open .b4:hover{{transform:translate(-74px,42px) scale(1.12);}}
    .stage.open .b5:hover{{transform:translate(74px,42px) scale(1.12);}}
    .stage.open .b6:hover{{transform:translate(0,84px) scale(1.12);border-color:#df7772;color:#df7772;box-shadow:0 10px 24px rgba(0,0,0,0.6),0 0 14px rgba(223,119,114,0.4);}}
    .fn-tip{{position:absolute;bottom:6px;left:50%;transform:translateX(-50%) translateY(6px);background:rgba(20,20,19,0.92);border:1px solid rgba(217,138,95,0.35);color:#ecebe4;font-size:10.5px;padding:3px 10px;border-radius:999px;white-space:nowrap;opacity:0;pointer-events:none;transition:opacity .16s ease,transform .16s ease;}}
    .fn-tip.show{{opacity:1;transform:translateX(-50%) translateY(0);}}
    </style></head><body>
    <div class="stage" id="stage">
      <div class="ring-outer"></div>
      <div class="ripple"></div>
      <button class="bubble b1" data-tip="Open Chat (Alt+C)" onclick="act('chat')">
        <svg viewBox="0 0 24 24"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
        <span>Chat</span>
      </button>
      <button class="bubble b2" data-tip="3D Neural Network" onclick="act('core')">
        <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/></svg>
        <span>Core</span>
      </button>
      <button class="bubble b3" data-tip="Tasks & Approvals" onclick="act('tasks')">
        <svg viewBox="0 0 24 24"><path d="M9 11l3 3L22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/></svg>
        <span>Tasks</span>
      </button>
      <button class="bubble b4" data-tip="Google & Devices" onclick="act('conn')">
        <svg viewBox="0 0 24 24"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>
        <span>Links</span>
      </button>
      <button class="bubble b5" data-tip="Show / Hide Window" onclick="act('toggle')">
        <svg viewBox="0 0 24 24"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18"/></svg>
        <span>Window</span>
      </button>
      <button class="bubble b6" data-tip="Stop SAM Completely" onclick="act('quit')">
        <svg viewBox="0 0 24 24"><path d="M18.36 6.64a9 9 0 1 1-12.73 0"/><line x1="12" y1="2" x2="12" y2="12"/></svg>
        <span>Quit</span>
      </button>
      <div class="orb" id="orb" title="Click for shortcuts · Drag to move">{orb_inner_html}</div>
      <div class="fn-tip" id="tip"></div>
    </div>
    <script>
    const orb=document.getElementById('orb'), stage=document.getElementById('stage'), tip=document.getElementById('tip');
    window.addEventListener('pywebviewready', ()=>{{ window.pywebview?.api?.set_orb_open?.(false, false); }});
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
      if(!moved) {{
        const isOpen = stage.classList.toggle('open');
        if(!isOpen) tip.classList.remove('show');
        window.pywebview?.api?.set_orb_open?.(isOpen, false);
      }}
    }});
    document.querySelectorAll('.bubble').forEach((b)=>{{
      b.addEventListener('mouseenter', ()=>{{
        tip.textContent=b.getAttribute('data-tip')||'';
        tip.classList.add('show');
        window.pywebview?.api?.set_orb_open?.(stage.classList.contains('open'), true);
      }});
      b.addEventListener('mouseleave', ()=>{{
        tip.classList.remove('show');
        window.pywebview?.api?.set_orb_open?.(stage.classList.contains('open'), false);
      }});
    }});
    function act(k){{
      tip.classList.remove('show');
      setTimeout(()=>{{
        stage.classList.remove('open');
        window.pywebview?.api?.set_orb_open?.(false, false);
      }}, 90);
      const a=window.pywebview?.api;
      if(!a) return;
      if(k==='chat') a.open_chat();
      else if(k==='core') a.open_view('overview');
      else if(k==='tasks') a.open_view('tasks');
      else if(k==='conn') a.open_view('connections');
      else if(k==='toggle') a.toggle_main();
      else if(k==='quit') a.quit_sam();
    }}
    </script></body></html>"""

    try:
        import ctypes
        sw = int(ctypes.windll.user32.GetSystemMetrics(0))
        sh = int(ctypes.windll.user32.GetSystemMetrics(1))
        ox, oy = max(20, sw - 280), max(20, sh - 300)
    except Exception:
        ox, oy = 1000, 600

    def _apply_orb_region(opened: bool, show_tip: bool = False) -> None:
        if os.name != "nt":
            return
        ow = orb_holder.get("orb")
        if ow is None:
            return
        try:
            import ctypes
            from ctypes import wintypes

            form = getattr(ow, "native", None)

            def _apply_on_ui() -> None:
                try:
                    if form is not None:
                        try:
                            import clr  # type: ignore
                            clr.AddReference("System.Drawing")
                            import System.Drawing as Drawing  # type: ignore

                            key = Drawing.Color.FromArgb(1, 2, 3)
                            if form.BackColor != key:
                                form.BackColor = key
                            if form.TransparencyKey != key:
                                form.TransparencyKey = key
                        except Exception:
                            pass

                    user32 = ctypes.windll.user32
                    gdi32 = ctypes.windll.gdi32
                    hwnd = None
                    try:
                        if form is not None and getattr(form, "Handle", None) is not None:
                            hwnd = int(form.Handle.ToInt64())
                    except Exception:
                        hwnd = None
                    if not hwnd:
                        hwnd = int(user32.FindWindowW(None, "SAM Orb") or 0)
                    if not hwnd:
                        return

                    rect = wintypes.RECT()
                    if not user32.GetClientRect(hwnd, ctypes.byref(rect)) or rect.right <= 0:
                        return
                    scale = float(rect.right) / 260.0

                    def _elliptic(cx: float, cy: float, r: float):
                        return gdi32.CreateEllipticRgn(
                            int(round((cx - r) * scale)),
                            int(round((cy - r) * scale)),
                            int(round((cx + r) * scale)),
                            int(round((cy + r) * scale)),
                        )

                    if not opened:
                        rgn = _elliptic(130.0, 130.0, 39.0)
                        if rgn:
                            if not user32.SetWindowRgn(hwnd, rgn, True):
                                gdi32.DeleteObject(rgn)
                        return

                    RGN_OR = 2
                    combined = _elliptic(130.0, 130.0, 41.0)
                    if not combined:
                        return
                    bubbles = [
                        (130.0, 46.0, 27.0),
                        (56.0, 88.0, 27.0),
                        (204.0, 88.0, 27.0),
                        (56.0, 172.0, 27.0),
                        (204.0, 172.0, 27.0),
                        (130.0, 214.0, 27.0),
                    ]
                    for bx, by, br in bubbles:
                        part = _elliptic(bx, by, br)
                        if part:
                            gdi32.CombineRgn(combined, combined, part, RGN_OR)
                            gdi32.DeleteObject(part)
                    if show_tip:
                        tip_rgn = gdi32.CreateRoundRectRgn(
                            int(round(30 * scale)),
                            int(round(232 * scale)),
                            int(round(230 * scale)),
                            int(round(258 * scale)),
                            int(round(14 * scale)),
                            int(round(14 * scale)),
                        )
                        if tip_rgn:
                            gdi32.CombineRgn(combined, combined, tip_rgn, RGN_OR)
                            gdi32.DeleteObject(tip_rgn)
                    if not user32.SetWindowRgn(hwnd, combined, True):
                        gdi32.DeleteObject(combined)
                except Exception:
                    pass

            if form is not None and getattr(form, "InvokeRequired", False):
                from System import Action  # type: ignore

                form.BeginInvoke(Action(_apply_on_ui))
            else:
                _apply_on_ui()
        except Exception:
            pass

    try:
        orb_win = webview.create_window(
            "SAM Orb",
            html=orb_html,
            width=260,
            height=260,
            x=ox,
            y=oy,
            frameless=True,
            transparent=True,
            on_top=True,
            resizable=False,
            js_api=api,
        )
        orb_holder["orb"] = orb_win
        try:
            orb_win.events.shown += lambda: _apply_orb_region(False, False)
            orb_win.events.loaded += lambda: _apply_orb_region(False, False)
        except Exception:
            pass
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
