"""runtime.models.session: one connected user's runtime context.

A Session is the thing the Session Manager tracks: it ties a
connection (a WebSocket, in ui_bridge) to a Conversation (chat
history) and a VoiceState, and is what diagnostics/session reports are
built from. It deliberately holds no reference to application internals
(no Brain, no EventBus) -- those are reached through
runtime.orchestrator's RuntimeContext, which a Session is handed by
reference where needed, keeping Session itself a plain, serializable
record.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .chat import Conversation
from .identifiers import new_id, now
from .voice import VoiceState


@dataclass(slots=True)
class Session:
    id: str
    conversation: Conversation
    voice: VoiceState
    created_at: float = field(default_factory=now)
    last_active_at: float = field(default_factory=now)
    client_meta: dict = field(default_factory=dict)
    connected: bool = True

    @classmethod
    def new(cls, *, client_meta: dict | None = None) -> "Session":
        session_id = new_id("sess")
        conversation = Conversation(id=new_id("conv"), session_id=session_id)
        voice = VoiceState(session_id=session_id)
        return cls(id=session_id, conversation=conversation, voice=voice, client_meta=client_meta or {})

    def touch(self) -> None:
        self.last_active_at = now()

    def to_summary_dict(self) -> dict:
        return {
            "id": self.id,
            "conversationId": self.conversation.id,
            "messageCount": len(self.conversation.messages),
            "createdAt": self.created_at,
            "lastActiveAt": self.last_active_at,
            "connected": self.connected,
            "voiceMode": self.voice.mode.value,
        }
