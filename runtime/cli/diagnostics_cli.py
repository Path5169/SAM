"""runtime.cli.diagnostics_cli: `python sam.py --diagnostic`.

A strict superset of integration_layer.health.health_check() -- reused
here, not re-derived, for application/brain/memory/subsystem health.
Adds exactly the checks that module's own docstring says it does not
make:

  * which STT/TTS dependency (if any) is actually importable
  * which wake-word backend a real LocalSpeechEngine actually loaded
  * whether a `node` binary is on PATH (informational only -- nothing
    in this application currently requires it; threat_monitor and
    reflex_engine were ported from TypeScript/Node subprocess to pure
    Python, see threat_monitor/ and
    core/reflex_engine/)
  * a real bind-and-release of the configured WebSocket port, not just
    a read of RuntimeContext.running

Boots one full RuntimeContext, runs every check against the live
objects, prints one combined report, shuts the application back down, and
returns a process exit code (0 healthy/degraded, 1 unhealthy) -- the
same convention any CLI health-check tool follows.
"""
from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from runtime.diagnostics.system_health import health_check, print_health_report

from ..orchestrator.bootstrap import start_runtime, stop_runtime


@dataclass(slots=True)
class VoiceCapabilityCheck:
    engine_class: str
    engine_available: bool
    stt_dependency: str
    stt_dependency_available: bool
    tts_dependency: str
    tts_dependency_available: bool
    wakeword_backend: str
    wakeword_is_real_keyword_spotter: bool


def _voice_capability_check(context) -> VoiceCapabilityCheck:
    engine = context.voice_runtime.engine if context.voice_runtime is not None else None
    engine_class = type(engine).__name__ if engine is not None else "none"

    stt_available = False
    try:
        import faster_whisper  # noqa: F401
        stt_available = True
    except ImportError:
        pass

    tts_dependency = "edge-tts"
    tts_available = False
    try:
        import edge_tts  # noqa: F401
        tts_available = True
    except ImportError:
        try:
            import pyttsx3  # noqa: F401
            tts_available = True
            tts_dependency = "pyttsx3 (offline fallback)"
        except ImportError:
            pass

    wakeword_backend = getattr(engine, "wakeword_backend_name", "n/a (NullSpeechEngine has no wake-word backend)")
    return VoiceCapabilityCheck(
        engine_class=engine_class,
        engine_available=bool(engine is not None and engine.is_available()),
        stt_dependency="faster-whisper",
        stt_dependency_available=stt_available,
        tts_dependency=tts_dependency,
        tts_dependency_available=tts_available,
        wakeword_backend=wakeword_backend,
        wakeword_is_real_keyword_spotter=wakeword_backend in ("porcupine", "openwakeword"),
    )


@dataclass(slots=True)
class ExternalToolCheck:
    name: str
    found: bool
    path: str | None
    detail: str


def _external_tool_checks() -> list[ExternalToolCheck]:
    node_path = shutil.which("node")
    return [
        ExternalToolCheck(
            name="node",
            found=node_path is not None,
            path=node_path,
            detail=(
                f"found at {node_path} -- not currently required by anything in this "
                "application (threat_monitor and reflex_engine were ported from TypeScript/"
                "Node subprocess to pure Python -- see threat_monitor/ "
                "and core/reflex_engine/); kept as an "
                "informational check in case a future polyglot component needs it again"
                if node_path is not None else
                "not found on PATH -- harmless: nothing in this application currently "
                "shells out to Node.js (threat_monitor and reflex_engine were ported "
                "from TypeScript to pure Python; see threat_monitor/ "
                "and core/reflex_engine/)"
            ),
        ),
    ]


async def _websocket_bind_check(host: str, port: int) -> tuple[bool, str]:
    """Actually binds websockets.serve(host, port) for one moment and
    releases it -- a real check of the real library against the real
    configured port, not an inference from RuntimeContext.running
    (which only tells you whether *this* process intends to serve, not
    whether the port and the websockets package both actually work).
    """
    try:
        import websockets
    except ImportError:
        return False, "the 'websockets' package is not installed (pip install -r runtime/requirements.txt)"

    async def _noop_handler(_ws) -> None:
        return None

    try:
        async with websockets.serve(_noop_handler, host, port):
            pass
        return True, f"bound and released ws://{host}:{port} successfully"
    except OSError as exc:
        # A diagnostic may run while the desktop launcher is already serving
        # SAM on its configured port.  Treating that normal situation as a
        # failed WebSocket capability makes the diagnostic misleading.  Check
        # that the listener is actually SAM by requiring its first auth frame,
        # rather than accepting any arbitrary process which happens to own the
        # port.
        if (
            getattr(exc, "winerror", None) == 10048
            or getattr(exc, "errno", None) in {48, 98}
            or "10048" in str(exc)
        ):
            try:
                async with websockets.connect(f"ws://{host}:{port}", open_timeout=2, close_timeout=2) as websocket:
                    raw = await websocket.recv()
                import json
                message = json.loads(raw)
                if message.get("type") == "auth_challenge":
                    return True, f"existing SAM endpoint on ws://{host}:{port} accepted a connection"
                return False, f"port {port} is occupied by a non-SAM WebSocket endpoint"
            except Exception as probe_exc:
                return False, f"port {port} is occupied and did not complete the SAM auth handshake: {probe_exc}"
        return False, f"could not bind ws://{host}:{port}: {exc}"


def _icon(ok: bool) -> str:
    # Windows consoles still commonly default to a legacy code page such as
    # CP1252.  Diagnostics are the recovery path when startup is unhealthy,
    # so their reporting must never be able to crash after a successful boot.
    return "OK" if ok else "FAIL"


async def run_diagnostic(*, application_root: Path | str | None, host: str, port: int, wake_word: str) -> int:
    print("Running SAM diagnostic -- booting the full application for live checks (this can take a few seconds)...\n")
    t0 = time.perf_counter()

    # A real LocalSpeechEngine is constructed (never raises -- every
    # dependency it touches is imported lazily, see
    # runtime/voice/engines/local_engine.py) specifically so the STT/
    # TTS/wake-word checks below report what is actually installed,
    # rather than always reporting "unavailable" the way the default
    # NullSpeechEngine would regardless of what's on the machine.
    from runtime.voice.engines import LocalSpeechEngine
    engine = LocalSpeechEngine()
    context = await start_runtime(
        application_root=application_root,
        speech_engine=engine,
        wake_word=wake_word,
        warm_up_embeddings=False,
    )
    boot_seconds = time.perf_counter() - t0

    report = health_check(context)
    voice = _voice_capability_check(context)
    tools = _external_tool_checks()
    ws_ok, ws_detail = await _websocket_bind_check(host, port)
    event_bus_ok = context.event_bridge is not None and context.router is not None

    print_health_report(report)

    print("--- Diagnostic Checklist --------------------------------------------")
    print(f"  {_icon(report.brain.status in ('healthy', 'degraded'))} brain loads               {report.brain.detail}")
    print(f"  {_icon(report.memory.status in ('healthy', 'degraded'))} memory loads              {report.memory.detail}")
    print(f"  {_icon(ws_ok)} websocket starts          {ws_detail}")
    print(f"  {_icon(context.voice_runtime is not None)} voice loads               VoiceRuntime constructed, engine={voice.engine_class}")
    print(f"  {_icon(voice.stt_dependency_available)} STT available             {voice.stt_dependency} importable={voice.stt_dependency_available}")
    print(f"  {_icon(voice.tts_dependency_available)} TTS available             {voice.tts_dependency} importable={voice.tts_dependency_available}")
    wakeword_note = (
        "" if voice.wakeword_is_real_keyword_spotter else
        " (RMS energy fallback -- not true keyword spotting; install pvporcupine or openwakeword)"
    )
    print(f"  {_icon(True)} wake word available       backend={voice.wakeword_backend}{wakeword_note}")
    print(f"  {_icon(event_bus_ok)} event bus operational     event_bus bridge attached={context.event_bridge is not None}")

    # Knowledge Graph + KAMS diagnostics
    _kg = getattr(context.application, "knowledge_graph", None)
    _kams = getattr(context.application, "kams_controller", None)
    _kg_ok = _kg is not None and _kg.is_healthy()
    _kg_detail = _kg.health_detail() if _kg else "not wired"
    _kams_ok = _kams is not None
    print(f"  {_icon(_kg_ok)} knowledge graph           {_kg_detail}")
    print(f"  {_icon(_kams_ok)} kams controller           {'active, goals=' + str(len(getattr(_kams, '_goals', {}) or {})) if _kams else 'not wired'}")
    print(
        f"  {_icon(voice.stt_dependency_available)} required models installed "
        f"faster-whisper package present={voice.stt_dependency_available} "
        "(model weights download from Hugging Face on first transcribe() call -- "
        "pre-cache them for fully offline use)"
    )
    for tool in tools:
        print(f"  {_icon(tool.found)} {tool.name:<25} {tool.detail}")
    print(f"\n  Boot time: {boot_seconds:.2f}s")
    print("---------------------------------------------------------------------\n")

    await stop_runtime(context)

    # Diagnostic mode is a deployment gate, not merely a status display.
    # The shipped Windows production launcher promises local voice support, so
    # a missing STT package must make the check fail rather than printing a red
    # cross and still returning exit code 0. TTS is allowed to use the documented
    # pyttsx3 fallback, and the RMS wake-word fallback is a degraded-but-usable
    # mode rather than a hard failure.
    required_ok = (
        report.overall_status != "unhealthy"
        and event_bus_ok
        and ws_ok
        and voice.engine_available
        and voice.stt_dependency_available
        and voice.tts_dependency_available
        and _kg_ok
        and _kams_ok
    )
    return 0 if required_ok else 1
