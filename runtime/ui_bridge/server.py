"""runtime.ui_bridge.server: the concrete WebSocket server.

Built against the `websockets` package. runtime/requirements.txt
declares this dependency for this module. Import is deferred into
serve() so importing runtime.ui_bridge doesn't require `websockets`
to be installed just to read the rest of the package.
"""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
from pathlib import Path

from hub.authority import (
    get_or_create_hub_id,
    get_or_create_master_key,
    update_device_last_seen,
    verify_auth_token,
    verify_device_token,
)
from hub.pairing import PairingState, get_pairing_manager
from ..connectivity.network import classify_remote_address, discover_network_endpoints

from ..contracts.speech import SpeechEngine
from ..models.voice import VoiceMode
from ..orchestrator.bootstrap import start_runtime, stop_runtime
from ..orchestrator.context import RuntimeContext
from .connection import ConnectionHandler

logger = logging.getLogger("runtime.ui_bridge.server")

AUTH_TIMEOUT_S = 15.0
MAX_PENDING_AUTH = 50

_pending_auth_count = 0
_active_device_sockets: dict[str, set] = {}


async def disconnect_device(device_id: str, reason: str = "device revoked") -> int:
    """Immediately close all live WebSockets for a revoked device."""
    sockets = list(_active_device_sockets.get(device_id, ()))
    closed = 0
    for ws in sockets:
        try:
            await ws.close(code=4403, reason=reason)
            closed += 1
        except Exception:
            pass
    return closed


async def _greet_desktop(context: RuntimeContext) -> None:
    """Speak once through the existing voice runtime before opening the mic.

    A short lived local session prevents the greeting from being sent to a
    remote client or mistaken for a reply to the first user message.
    """
    voice = context.voice_runtime
    if voice is None or not voice.engine.is_available():
        return
    session = context.sessions.create(client_meta={"transport": "desktop_greeting"})
    voice.enable_local_playback(session.id)
    try:
        await voice.speak(session.id, "SAM is ready, sir.")
    except Exception:
        logger.warning("desktop greeting could not be spoken", exc_info=True)
    finally:
        voice.disable_local_playback(session.id)
        context.sessions.remove(session.id)


async def _authenticate(websocket, master_key: str, context: RuntimeContext | None = None) -> tuple[bool, str | None]:
    """Challenge-response handshake, run before any Session or
    ConnectionHandler is created for a new connection.

    Supports:
    1. Standard per-device HMAC-SHA256 (`auth_response` with `device_id`)
    2. Legacy shared master key (`auth_response` without `device_id`)
    3. Short-lived QR pairing (`pair_request`), held in an unprivileged wait
       loop until approved/rejected on Desktop.
    """
    challenge = secrets.token_hex(16)
    try:
        await websocket.send(json.dumps({"type": "auth_challenge", "payload": {"challenge": challenge}}))
        raw = await asyncio.wait_for(websocket.recv(), timeout=AUTH_TIMEOUT_S)
        msg = json.loads(raw)
        if not isinstance(msg, dict):
            raise ValueError(f"expected a JSON object, got {type(msg).__name__}")
        msg_type = msg.get("type")
        payload = msg.get("payload") if isinstance(msg.get("payload"), dict) else {}

        if msg_type == "pair_request":
            await _handle_pairing_handshake(websocket, payload, context)
            # Pairing connections close after delivering credentials so the mobile
            # client reconnects cleanly using its newly issued device_id + key.
            return False, None

        token = payload.get("token", "")
        device_id = payload.get("device_id", "")

        if msg_type != "auth_response":
            ok = False
        elif device_id:
            ok = verify_device_token(device_id, challenge, token)
        else:
            ok = verify_auth_token(master_key, challenge, token)

        if not ok:
            reason = "device revoked or unknown" if device_id else "invalid token"
            await websocket.send(json.dumps({"type": "auth_failed", "payload": {"reason": reason}}))
            return False, None
        return True, (device_id or None)
    except Exception as exc:
        logger.warning("auth handshake failed: %r", exc)
        try:
            await websocket.send(json.dumps({"type": "auth_failed", "payload": {"reason": "handshake error"}}))
        except Exception as notify_exc:
            logger.debug("could not send auth_failed notice (connection likely already gone): %r", notify_exc)
        return False, None


async def _handle_pairing_handshake(websocket, payload: dict, context: RuntimeContext | None) -> None:
    """Unprivileged pairing wait loop: claims a QR session and awaits desktop approval."""
    pm = get_pairing_manager()
    pairing_id = str(payload.get("pairing_id", "")).strip()
    challenge = str(payload.get("challenge", "")).strip()
    device_name = str(payload.get("device_name", "SAM Mobile")).strip()
    device_model = str(payload.get("device_model", "")).strip() or None
    remote = getattr(websocket, "remote_address", None)
    remote_ip = remote[0] if isinstance(remote, (tuple, list)) and remote else str(remote or "")

    ok, reason, session = pm.claim_session(
        pairing_id=pairing_id,
        challenge=challenge,
        device_name=device_name,
        device_model=device_model,
        remote_addr=remote_ip,
    )
    if not ok or session is None:
        await websocket.send(json.dumps({"type": "pair_rejected", "payload": {"reason": reason, "pairing_id": pairing_id}}))
        return

    await websocket.send(json.dumps({"type": "pair_state", "payload": session.to_public_dict()}))
    if context is not None:
        from ..models.events import RuntimeEvent, RuntimeEventKind
        await context.router.publish(RuntimeEvent(
            kind=RuntimeEventKind.NOTICE,
            session_id=None,
            payload={"activity": "pairing_requested", "pairing": session.to_public_dict()},
        ))

    # Poll until approved, rejected, or expired
    while True:
        await asyncio.sleep(0.5)
        cur = pm.get_session(pairing_id)
        if cur is None or cur.state == PairingState.EXPIRED:
            await websocket.send(json.dumps({"type": "pair_rejected", "payload": {"reason": "pairing_expired", "pairing_id": pairing_id}}))
            return
        if cur.state == PairingState.REJECTED:
            await websocket.send(json.dumps({"type": "pair_rejected", "payload": {"reason": "rejected_by_desktop", "pairing_id": pairing_id}}))
            return
        if cur.state == PairingState.AUTHENTICATING and cur.issued_device_id and cur.issued_device_key:
            await websocket.send(json.dumps({
                "type": "pair_approved",
                "payload": {
                    "pairing_id": pairing_id,
                    "device_id": cur.issued_device_id,
                    "device_key": cur.issued_device_key,
                    "hub_id": get_or_create_hub_id(),
                    "hub_name": cur.hub_name,
                },
            }))
            pm.mark_connected(pairing_id)
            if context is not None:
                from ..models.events import RuntimeEvent, RuntimeEventKind
                await context.router.publish(RuntimeEvent(
                    kind=RuntimeEventKind.NOTICE,
                    session_id=None,
                    payload={"activity": "pairing_completed", "pairing": cur.to_public_dict()},
                ))
            return


async def serve(
    *,
    host: str = "127.0.0.1",
    port: int = 8899,
    application_root: Path | str | None = None,
    speech_engine: SpeechEngine | None = None,
    context: RuntimeContext | None = None,
    wake_word: str = "hey sam",
    enable_server_microphone_attention: bool = False,
    server_microphone_conversation_mode: VoiceMode | None = None,
    ready_event: "object | None" = None,
    ping_interval: float | None = 20.0,
    ping_timeout: float | None = 300.0,
) -> None:
    """Starts the application (unless an already-running RuntimeContext is
    passed in) and serves WebSocket connections until cancelled.
    Each connection gets its own Session (see ConnectionHandler) --
    "handle multiple conversations" from the spec is therefore
    automatic: every browser tab/client is its own session by
    construction, not a special mode.

    ready_event: optional asyncio.Event. If given, it is set right
    after the listening socket is actually bound (not before), so
    callers can await it instead of assuming serve() is ready as soon
    as it's been scheduled with ensure_future()/create_task().

    ping_interval / ping_timeout: forwarded to websockets.serve() (has
    no effect on the stdlib _ws_shim fallback, which sends no ping
    frames at all). websockets' own defaults are 20s/20s, which is
    too tight for this server: the first Brain turn on a session pays
    for a cold SentenceTransformer load (~30s+ observed) inline in the
    request path, and a ping that goes unanswered for
    ping_timeout seconds while the handler is blocked on that load
    gets the connection killed by the library with
    ConnectionClosedError before the response can be sent -- the
    symptom looks like the client vanished, but it's actually the
    server's own keepalive tearing down the socket out from under a
    slow-but-live handler. 120s comfortably covers observed cold-start
    latency; set ping_timeout=None to disable the timeout entirely
    (pings still sent every ping_interval, but a slow pong never
    triggers a close) if cold-start time is unbounded in your
    environment. The real fix is to warm the embedding model during
    application birth instead of on first request (see
    runtime.orchestrator.bootstrap.start_runtime) so this timeout stops
    needing to be this generous; raising it here is what keeps existing
    sessions alive in the meantime.

    enable_server_microphone_attention: passed straight through to
    start_runtime() -- see that function's docstring. Ambient
    attention only; does not by itself start a conversation.

    server_microphone_conversation_mode: if set (VoiceMode.WAKE_WORD
    or VoiceMode.CONTINUOUS), also starts a
    runtime.voice.server_listener.ServerMicrophoneListener for the
    full always-listening desktop conversational loop (capture -> VAD
    -> wake word -> Brain -> speech), independent of any browser
    client. Requires a real speech_engine (NullSpeechEngine can't
    transcribe anything, so this would just sit idle). If the
    microphone can't actually be opened (no hardware, no PortAudio),
    this is logged and the websocket/browser path continues completely
    unaffected -- see MicrophoneNotAvailableError handling below.
    """
    try:
        import websockets
        _ws_serve = websockets.serve
    except ImportError:
        logger.warning(
            "websockets package not installed: using stdlib WebSocket shim. "
            "Install websockets>=12.0 for production use: pip install websockets"
        )
        from . import _ws_shim
        websockets = _ws_shim
        _ws_serve = _ws_shim.serve

    owns_context = context is None
    if context is None:
        context = await start_runtime(
            application_root=application_root, speech_engine=speech_engine, wake_word=wake_word,
            enable_server_microphone_attention=enable_server_microphone_attention,
        )

    server_mic_listener = None
    if context.voice_runtime is not None:
        from ..voice.server_audio import MicrophoneNotAvailableError
        from ..voice.server_listener import ServerMicrophoneListener
        server_mic_listener = ServerMicrophoneListener(context)
        context.server_microphone_listener = server_mic_listener
        if server_microphone_conversation_mode is not None:
            await _greet_desktop(context)
            try:
                session_id = await server_mic_listener.start(mode=server_microphone_conversation_mode)
                logger.info("server microphone listening: session=%s mode=%s", session_id, server_microphone_conversation_mode.value)
            except MicrophoneNotAvailableError as exc:
                logger.warning("server microphone could not start (%s)", exc)

    master_key = get_or_create_master_key()

    async def handler(websocket) -> None:
        global _pending_auth_count
        remote = getattr(websocket, "remote_address", None)
        remote_ip = remote[0] if isinstance(remote, (tuple, list)) and remote else str(remote or "")
        transport = classify_remote_address(remote_ip)
        client_meta = {"remote": remote, "transport": transport}

        if _pending_auth_count >= MAX_PENDING_AUTH:
            logger.warning(
                "connection rejected (too many pending auth handshakes, %d >= %d): remote=%s",
                _pending_auth_count, MAX_PENDING_AUTH, remote,
            )
            await websocket.close(code=1013, reason="server busy, try again shortly")
            return

        _pending_auth_count += 1
        try:
            authenticated, device_id = await _authenticate(websocket, master_key, context)
        finally:
            _pending_auth_count -= 1

        if not authenticated:
            logger.warning("connection rejected (auth failed or pairing ended): remote=%s", remote)
            await websocket.close(code=4401, reason="authentication failed")
            return

        if device_id:
            client_meta["device_id"] = device_id
            _active_device_sockets.setdefault(device_id, set()).add(websocket)
            update_device_last_seen(device_id, transport)

        conn = ConnectionHandler(context, websocket.send, client_meta=client_meta)
        await conn.open()
        logger.info("connection opened: session=%s remote=%s device=%s transport=%s", conn.session.id, remote, device_id, transport)
        try:
            await conn.run(_text_frames(websocket))
        finally:
            if device_id and device_id in _active_device_sockets:
                _active_device_sockets[device_id].discard(websocket)
                if not _active_device_sockets[device_id]:
                    _active_device_sockets.pop(device_id, None)
            logger.info("connection closed: session=%s", conn.session.id)

    bind_hosts = discover_network_endpoints(port=port).bind_hosts if host == "auto" else [host]
    from contextlib import AsyncExitStack
    try:
        async with AsyncExitStack() as stack:
            for bh in bind_hosts:
                await stack.enter_async_context(_ws_serve(
                    handler, bh, port,
                    ping_interval=ping_interval, ping_timeout=ping_timeout,
                ))
                logger.info("UI Bridge listening on ws://%s:%s", bh, port)
            if ready_event is not None:
                ready_event.set()
            await asyncio.Future()  # run forever until cancelled
    finally:
        if server_mic_listener is not None:
            await server_mic_listener.stop()
        context.server_microphone_listener = None
        if owns_context:
            await stop_runtime(context)


async def _text_frames(websocket):
    """Normalizes websockets' async iteration (which yields str or
    bytes depending on frame type) down to str, decoding bytes frames
    as UTF-8. Binary audio frames are sent via base64-in-JSON
    (see protocol.py's voice_ptt_stop/voice_audio_chunk payload shape)
    rather than raw binary WebSocket frames, so every inbound frame
    here is expected to be text already; this guard exists so a
    misbehaving client sending raw binary doesn't crash the connection
    loop with a TypeError deep inside json.loads.
    """
    try:
        async for frame in websocket:
            if isinstance(frame, bytes):
                yield frame.decode("utf-8", errors="replace")
            else:
                yield frame
    except Exception as exc:
        try:
            from websockets.exceptions import ConnectionClosed
            if isinstance(exc, ConnectionClosed):
                return
        except ImportError:
            pass
        raise
