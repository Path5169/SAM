"""hub.registry: registry of connected spokes, optionally durable.

`SpokeRegistry` itself is still the in-memory source of truth callers read
from (fast, lock-guarded dict access, unchanged). What's new is an optional
`persistence` backend (hub.storage.HubPersistence): when supplied, every
mutation is written through to SQLite, and `load_from_persistence()`
repopulates the in-memory state from disk once at startup. A hub restart no
longer means every paired spoke's info and conversation feed vanish -- see
hub/storage.py's module docstring for the "why".

Passing `persistence=None` (the default for a bare `SpokeRegistry()`, e.g.
in tests) preserves the exact previous pure-in-memory behavior.
"""
from __future__ import annotations
import logging
import threading
from typing import Any, Callable
from .models import SpokeInfo, ConversationTurn

log = logging.getLogger("hub.registry")

class SpokeRegistry:
    def __init__(self, persistence: Any | None = None):
        self._lock = threading.Lock()
        self._spokes:   dict[str, SpokeInfo]            = {}
        self._senders:  dict[str, Callable[[str], Any]] = {}
        self._feeds:    dict[str, list[ConversationTurn]] = {}
        self._listeners: list[Callable[[dict], None]]   = []
        self._persistence = persistence

    def load_from_persistence(self) -> None:
        """Repopulate spokes/feeds from disk. Call once at startup, before
        any live connection registers. Loaded spokes are not "connected"
        in the WebSocket sense (no sender callback exists for them yet --
        `send_to_spoke` will just return False until they reconnect), but
        their last-known info and conversation history are available
        immediately instead of appearing empty until a fresh register()."""
        if self._persistence is None:
            return
        with self._lock:
            for info in self._persistence.load_all_spokes():
                self._spokes[info.spoke_id] = info
            self._feeds.update(self._persistence.load_all_feeds())
        log.info("Loaded %d spoke(s) and %d feed(s) from persistence",
                  len(self._spokes), len(self._feeds))

    def register(self, info: SpokeInfo, sender: Callable) -> None:
        with self._lock:
            self._spokes[info.spoke_id]  = info
            self._senders[info.spoke_id] = sender
            self._feeds.setdefault(info.spoke_id, [])  # keep any persisted feed instead of wiping it
        if self._persistence is not None:
            self._persistence.upsert_spoke(info)
        log.info("Spoke registered: %s", info.nickname)
        self._push({"type":"spoke_joined","payload":info.to_dict()})

    def unregister(self, spoke_id: str) -> None:
        with self._lock:
            self._spokes.pop(spoke_id, None)
            self._senders.pop(spoke_id, None)
        if self._persistence is not None:
            self._persistence.delete_spoke(spoke_id)
        self._push({"type":"spoke_left","payload":{"spoke_id":spoke_id}})

    def update(self, spoke_id: str, **kw) -> None:
        with self._lock:
            info = self._spokes.get(spoke_id)
            if info is None: return
            for k,v in kw.items():
                if hasattr(info,k): setattr(info,k,v)
        spoke = self._spokes.get(spoke_id)
        if spoke is None: return
        if self._persistence is not None:
            self._persistence.upsert_spoke(spoke)
        self._push({"type":"spoke_updated","payload":spoke.to_dict()})

    def add_turn(self, turn: ConversationTurn) -> None:
        with self._lock:
            feed = self._feeds.setdefault(turn.spoke_id, [])
            feed.append(turn)
            if len(feed) > 200: feed.pop(0)
        if self._persistence is not None:
            self._persistence.add_turn(turn)
        self._push({"type":"conversation_turn","payload":turn.to_dict()})

    def get_feed(self, spoke_id: str) -> list[ConversationTurn]:
        with self._lock: return list(self._feeds.get(spoke_id,[]))

    async def send_to_spoke(self, spoke_id: str, frame: str) -> bool:
        with self._lock: sender = self._senders.get(spoke_id)
        if sender is None: return False
        try:
            await sender(frame); return True
        except Exception as e:
            log.warning("Send to %s failed: %s", spoke_id, e); return False

    def all_spokes(self) -> list[SpokeInfo]:
        with self._lock: return list(self._spokes.values())

    def get_spoke(self, spoke_id: str) -> SpokeInfo | None:
        with self._lock: return self._spokes.get(spoke_id)

    def add_listener(self, fn: Callable) -> None:
        with self._lock: self._listeners.append(fn)

    def remove_listener(self, fn: Callable) -> None:
        with self._lock:
            try: self._listeners.remove(fn)
            except ValueError: pass

    def _push(self, event: dict) -> None:
        with self._lock: fns = list(self._listeners)
        for fn in fns:
            try: fn(event)
            except Exception: pass
