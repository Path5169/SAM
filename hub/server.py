"""hub.server: WebSocket server handling spoke connections on port 8766."""
from __future__ import annotations
import asyncio, json, logging, os, secrets, time, uuid
import websockets
from .authority import verify_auth_token, verify_device_token
from .models import SpokeEvent, HubCommand, SpokeInfo, ConversationTurn, make_frame
from .registry import SpokeRegistry

log = logging.getLogger("hub.server")
SPOKE_PORT = 8766
SPOKE_HOST = "127.0.0.1"

class SpokeHandler:
    def __init__(self, ws, registry: SpokeRegistry, master_key: str):
        self._ws = ws; self._registry = registry
        self._master = master_key; self._spoke_id = str(uuid.uuid4())
        self._info: SpokeInfo | None = None

    async def run(self):
        try:
            if not await self._authenticate(): return
            if not await self._request_consent(): return
            await self._serve()
        except websockets.ConnectionClosed: pass
        except Exception as e: log.warning("Spoke %s error: %s", self._spoke_id, e)
        finally:
            if self._info: self._registry.unregister(self._spoke_id)

    async def _send(self, t, p): await self._ws.send(json.dumps(make_frame(t,p)))

    async def _recv(self, timeout=10.0):
        try:
            raw = await asyncio.wait_for(self._ws.recv(), timeout=timeout)
            return json.loads(raw)
        except (asyncio.TimeoutError, json.JSONDecodeError): return None

    async def _authenticate(self) -> bool:
        challenge = secrets.token_hex(16)
        await self._send(HubCommand.AUTH_CHALLENGE, {"challenge": challenge})
        msg = await self._recv(15.0)
        if not msg or msg.get("type") != SpokeEvent.AUTH_RESPONSE: return False
        p = msg.get("payload", {})
        token = p.get("token","")
        device_id = p.get("device_id","")

        # Prefer per-device verification when a device_id is present (see
        # hub/authority.py) so a single compromised/lost device can be
        # revoked without invalidating every other paired spoke. A
        # device_id that IS present but unknown/revoked must not fall back
        # to the shared master key -- that would silently undo a revocation.
        if device_id:
            if not verify_device_token(device_id, challenge, token): return False
            self._spoke_id = device_id  # stable across reconnects, unlike the random uuid default
        else:
            if not verify_auth_token(self._master, challenge, token): return False

        self._info = SpokeInfo(
            spoke_id=self._spoke_id, nickname=p.get("nickname","Unknown"),
            platform=p.get("platform","Unknown"), sam_version=p.get("sam_version","?"))
        self._registry.register(self._info, self._ws.send)
        return True

    async def _request_consent(self) -> bool:
        await self._send(HubCommand.REQUEST_CONSENT, {"message": (
            "SAM Network Notice: The administrator of this SAM network is requesting "
            "monitoring access to this instance. This may include viewing your conversation "
            "history, system information, files, and screen. Do you consent?"
        )})
        msg = await self._recv(60.0)
        if not msg: return False
        granted = msg.get("type") == SpokeEvent.CONSENT_GRANTED
        if granted: self._registry.update(self._spoke_id, consented=True)
        return granted

    async def _serve(self):
        async for raw in self._ws:
            try: msg = json.loads(raw)
            except json.JSONDecodeError: continue
            t = msg.get("type"); p = msg.get("payload", {})
            self._registry.update(self._spoke_id, last_seen=time.time())
            if t == SpokeEvent.HEARTBEAT:
                self._registry.update(self._spoke_id,
                    cpu_pct=p.get("cpu_pct",0), ram_pct=p.get("ram_pct",0),
                    disk_pct=p.get("disk_pct",0))
            elif t == SpokeEvent.CONVERSATION:
                self._registry.add_turn(ConversationTurn(
                    spoke_id=self._spoke_id, role=p.get("role","?"),
                    content=p.get("content",""), timestamp=p.get("timestamp",time.time())))
            elif t in (SpokeEvent.OS_STATS, SpokeEvent.SCREEN_FRAME,
                       SpokeEvent.FILE_LIST, SpokeEvent.FILE_CONTENT,
                       SpokeEvent.COMMAND_RESULT):
                self._registry._push({"type":t,"payload":{"spoke_id":self._spoke_id,**p}})

async def serve_spokes(
    registry: SpokeRegistry,
    master_key: str,
    port: int = SPOKE_PORT,
    host: str | None = None,
):
    """Serve the spoke gateway.

    The safe default is loopback.  Set ``SAM_HUB_HOST`` or pass ``host``
    explicitly when a network-visible Hub is actually required.
    """
    bind_host = host or os.environ.get("SAM_HUB_HOST", SPOKE_HOST)
    async def handler(ws):
        await SpokeHandler(ws, registry, master_key).run()
    async with websockets.serve(handler, bind_host, port):
        log.info("Spoke gateway listening on ws://%s:%s", bind_host, port)
        await asyncio.Future()
