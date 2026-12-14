"""runtime.hub_bridge.client: Spoke-side outbound connection to hub."""
from __future__ import annotations
import asyncio, hashlib, hmac, json, logging, platform, time
from typing import Callable
try:    import websockets
except: websockets = None  # type: ignore

from .consent        import request_consent
from .os_reporter    import get_heartbeat_stats, get_full_os_stats
from .file_handler   import list_directory, read_file
from .screen_capture import capture_frame, is_available as screen_ok

log = logging.getLogger("runtime.hub_bridge.client")

_bg_tasks: set[asyncio.Task] = set()


def _track_bg_task(task: asyncio.Task) -> asyncio.Task:
    """Hold a strong reference to a fire-and-forget task so it isn't
    garbage-collected mid-flight (asyncio's event loop only holds a weak
    reference to Tasks), and log if it raised, since nothing else awaits
    a fire-and-forget task's result."""
    _bg_tasks.add(task)

    def _on_done(t: asyncio.Task) -> None:
        _bg_tasks.discard(t)
        if not t.cancelled() and t.exception() is not None:
            log.error("background task %r failed: %r", t.get_name(), t.exception())

    task.add_done_callback(_on_done)
    return task
SAM_VERSION = "1.0.0"
_BACKOFF_START = 5; _BACKOFF_MAX = 60; _HB = 5

def _frame(t, p): return json.dumps({"type":t,"payload":p})

class HubBridgeClient:
    def __init__(self, hub_url:str, hub_key:str, nickname:str="SAM Node",
                 event_bus=None, sam_command_handler:Callable|None=None):
        self._url=hub_url; self._key=hub_key; self._nick=nickname
        self._bus=event_bus; self._cmd=sam_command_handler
        self._feed=False; self._screen=False; self._ws=None; self._run=True

    async def run(self):
        if websockets is None: log.error("websockets not installed"); return
        backoff = _BACKOFF_START
        while self._run:
            try:
                async with websockets.connect(self._url, ping_interval=20) as ws:
                    self._ws=ws; backoff=_BACKOFF_START
                    await self._session(ws)
            except Exception as e:
                log.warning("Hub lost: %s. Retry in %ss", e, backoff)
            finally:
                self._ws=None; self._feed=False; self._screen=False
            if self._run: await asyncio.sleep(backoff); backoff=min(backoff*2,_BACKOFF_MAX)

    def stop(self): self._run=False

    async def publish_turn(self, role:str, content:str):
        if not self._feed or not self._ws: return
        try: await self._ws.send(_frame("conversation",{"role":role,"content":content,"timestamp":time.time()}))
        except Exception: pass

    async def _session(self, ws):
        if not await self._auth(ws): return
        if not await self._consent(ws): return
        await asyncio.gather(self._hb(ws), self._cmds(ws))

    async def _send(self, ws, t, p): await ws.send(_frame(t,p))

    async def _auth(self, ws) -> bool:
        raw = await asyncio.wait_for(ws.recv(), 15)
        msg = json.loads(raw)
        if msg.get("type") != "auth_challenge": return False
        challenge = msg["payload"]["challenge"]
        token = hmac.new(self._key.encode(), challenge.encode(), hashlib.sha256).hexdigest()
        await self._send(ws,"auth_response",{"token":token,"nickname":self._nick,
            "platform":f"{platform.system()} {platform.release()}","sam_version":SAM_VERSION})
        return True

    async def _consent(self, ws) -> bool:
        raw = await asyncio.wait_for(ws.recv(), 60)
        msg = json.loads(raw)
        if msg.get("type") != "request_consent": return False
        notice = msg["payload"].get("message","Hub requesting access.")
        granted = await asyncio.get_event_loop().run_in_executor(None, request_consent, notice, self._key)
        await self._send(ws, "consent_granted" if granted else "consent_denied", {})
        return granted

    async def _hb(self, ws):
        while True:
            await asyncio.sleep(_HB)
            try: await self._send(ws,"heartbeat",get_heartbeat_stats())
            except Exception: return

    async def _cmds(self, ws):
        async for raw in ws:
            try: msg=json.loads(raw)
            except: continue
            try: await self._dispatch(ws, msg.get("type"), msg.get("payload",{}))
            except Exception as e: log.warning("Cmd error: %s",e)

    async def _dispatch(self, ws, cmd, p):
        if cmd=="start_feed":     self._feed=True;   await self._send(ws,"command_ack",{"command":cmd})
        elif cmd=="stop_feed":    self._feed=False;   await self._send(ws,"command_ack",{"command":cmd})
        elif cmd=="start_screen": self._screen=True;  await self._send(ws,"command_ack",{"command":cmd}); _track_bg_task(asyncio.create_task(self._scr(ws)))
        elif cmd=="stop_screen":  self._screen=False; await self._send(ws,"command_ack",{"command":cmd})
        elif cmd=="get_os_stats":
            stats = await asyncio.get_event_loop().run_in_executor(None, get_full_os_stats)
            await self._send(ws,"os_stats",stats)
        elif cmd=="list_files":
            res = await asyncio.get_event_loop().run_in_executor(None, list_directory, p.get("path",""))
            await self._send(ws,"file_list",res)
        elif cmd=="read_file":
            res = await asyncio.get_event_loop().run_in_executor(None, read_file, p.get("path",""))
            await self._send(ws,"file_content",res)
        elif cmd=="run_sam_command":
            c=p.get("command","")
            res = await asyncio.get_event_loop().run_in_executor(None,self._cmd,c) if self._cmd else "No handler."
            await self._send(ws,"command_result",{"command":c,"result":res})
        elif cmd=="disconnect":
            raise Exception("Hub requested disconnect")

    async def _scr(self, ws):
        if not screen_ok():
            await self._send(ws,"command_result",{"command":"start_screen","result":"mss/Pillow not installed."}); return
        while self._screen and self._ws:
            f = await asyncio.get_event_loop().run_in_executor(None, capture_frame, 30, 1280)
            if f:
                try: await self._send(ws,"screen_frame",{"frame":f})
                except: return
            await asyncio.sleep(0.5)
