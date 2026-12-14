"""runtime.session.manager: the Session Manager.

Tracks every connected session in-process (a plain dict; this is a
runtime, not a database -- see the docstring in runtime.models.session
for why Session itself stays a plain record). Sessions persist for the
life of the runtime process; restoring sessions across process
restarts is a real, separate concern noted at the bottom of this file
rather than silently unimplemented.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from ..models.chat import ChatMessage, Conversation, MessageStatus
from ..models.identifiers import InputModality, TurnRole
from ..models.session import Session
from ..models.voice import VoiceState

logger = logging.getLogger("runtime.session")


class SessionNotFoundError(KeyError):
    """Raised when a required session ID does not exist."""


class SessionManager:
    def __init__(self, *, store_path: Path | str | None = None) -> None:
        self._sessions: dict[str, Session] = {}
        self._store_path: Path | None = Path(store_path) if store_path else None
        if self._store_path is not None and self._store_path.is_file():
            self._load()

    def create(self, *, client_meta: dict | None = None) -> Session:
        session = Session.new(client_meta=client_meta)
        self._sessions[session.id] = session
        logger.info("session created: %s", session.id)
        self.save()
        return session

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def require(self, session_id: str) -> Session:
        session = self.get(session_id)
        if session is None:
            raise SessionNotFoundError(session_id)
        return session

    def list_active(self) -> list[Session]:
        return [s for s in self._sessions.values() if s.connected]

    def list_all(self) -> list[Session]:
        return list(self._sessions.values())

    def mark_disconnected(self, session_id: str) -> None:
        session = self._sessions.get(session_id)
        if session is not None:
            session.connected = False
            logger.info("session disconnected: %s", session_id)
            self.save()

    def mark_reconnected(self, session_id: str) -> Session | None:
        session = self._sessions.get(session_id)
        if session is not None:
            session.connected = True
            session.touch()
            logger.info("session reconnected: %s", session_id)
            self.save()
        return session

    def append_message(self, session_id: str, message: ChatMessage) -> None:
        session = self.require(session_id)
        session.conversation.append(message)
        session.touch()
        self.save()

    def remove(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self.save()

    def count(self) -> int:
        return len(self._sessions)

    def save(self) -> None:
        """Persist sessions to disk if store_path is configured."""
        if self._store_path is None:
            return
        try:
            self._store_path.parent.mkdir(parents=True, exist_ok=True)
            ordered = sorted(self._sessions.values(), key=lambda s: s.last_active_at, reverse=True)[:50]
            payload = []
            for s in ordered:
                msgs = [
                    {
                        "id": m.id,
                        "session_id": m.session_id,
                        "role": m.role.value,
                        "content": m.content,
                        "modality": m.modality.value,
                        "status": m.status.value,
                        "created_at": m.created_at,
                        "error": m.error,
                        "thought": m.thought,
                        "duration_s": m.duration_s,
                    }
                    for m in s.conversation.messages[-100:]
                    if m.status == MessageStatus.COMPLETE
                ]
                payload.append({
                    "id": s.id,
                    "conversation_id": s.conversation.id,
                    "created_at": s.created_at,
                    "last_active_at": s.last_active_at,
                    "client_meta": {k: v for k, v in (s.client_meta or {}).items() if isinstance(v, (str, int, float, bool))},
                    "messages": msgs,
                })
            tmp = self._store_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._store_path)
        except Exception:
            logger.debug("SessionManager.save() failed (non-fatal)", exc_info=True)

    def _load(self) -> None:
        if self._store_path is None or not self._store_path.is_file():
            return
        try:
            raw = json.loads(self._store_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return
            for item in raw:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                sid = str(item["id"])
                conv_id = str(item.get("conversation_id") or f"conv_{sid}")
                msgs: list[ChatMessage] = []
                for m in item.get("messages") or []:
                    if not isinstance(m, dict):
                        continue
                    try:
                        msgs.append(ChatMessage(
                            id=str(m["id"]),
                            session_id=str(m.get("session_id") or sid),
                            role=TurnRole(str(m.get("role", "user"))),
                            content=str(m.get("content", "")),
                            modality=InputModality(str(m.get("modality", "text"))),
                            status=MessageStatus(str(m.get("status", "complete"))),
                            created_at=float(m.get("created_at") or 0.0),
                            error=m.get("error"),
                            thought=m.get("thought"),
                            duration_s=m.get("duration_s"),
                        ))
                    except Exception:
                        continue
                conv = Conversation(id=conv_id, session_id=sid, messages=msgs)
                sess = Session(
                    id=sid,
                    conversation=conv,
                    voice=VoiceState(session_id=sid),
                    created_at=float(item.get("created_at") or 0.0),
                    last_active_at=float(item.get("last_active_at") or 0.0),
                    client_meta=dict(item.get("client_meta") or {}),
                    connected=False,
                )
                self._sessions[sid] = sess
            logger.info("restored %d session(s) from %s", len(self._sessions), self._store_path)
        except Exception:
            logger.warning("SessionManager._load() failed (non-fatal)", exc_info=True)
    
    def restore(self, session: Session) -> None:
        """Re-admit a previously-serialized Session (e.g. loaded from a
        store a deployer wires up). Marks it connected=False until a
        real client reattaches.
        """
        session.connected = False
        self._sessions[session.id] = session
