"""runtime.models.chat: the message/conversation shapes the chat
runtime, session manager, and UI bridge all share.

These are runtime-owned types. They are not a redeclaration of
anything Brain already owns -- Brain's own working_memory stores
(role, content) turns internally (brain/memory/working.py via
add_turn()) for its own cognitive use (attention, consolidation).
ChatMessage is the superset a UI needs: stable ids for React keys,
per-message timestamps, modality, and delivery status -- none of
which working_memory's internal turns expose or need to expose.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .identifiers import InputModality, TurnRole, new_id, now


class MessageStatus(str, Enum):
    PENDING = "pending"      # accepted by runtime, not yet sent to Brain
    THINKING = "thinking"    # Brain.think() in flight
    COMPLETE = "complete"    # response received
    FAILED = "failed"        # Brain.think() raised, or application unavailable


@dataclass(slots=True)
class ChatMessage:
    id: str
    session_id: str
    role: TurnRole
    content: str
    modality: InputModality = InputModality.TEXT
    status: MessageStatus = MessageStatus.COMPLETE
    created_at: float = field(default_factory=now)
    error: str | None = None
    # Additive, minimal surface for a text-in/image-out turn (e.g. a
    # TaskType.IMAGE_GENERATION dispatch through ModelGateway.generate_image
    # -- see runtime.chat.runtime._handle_input). Each entry is
    # {"type": "image", "mime": "image/png", "data_b64": <str>}. This is
    # deliberately NOT the same thing as image-in/vision support (an
    # uploaded photo the user asks about) -- that needs a new
    # InputModality and real attachment-on-the-way-IN handling, a bigger
    # piece of work tracked separately. Default empty list keeps every
    # existing caller/to_dict() consumer unaffected.
    attachments: list = field(default_factory=list)
    thought: str | None = None
    thought_steps: list = field(default_factory=list)
    duration_s: float | None = None

    @classmethod
    def user_message(cls, session_id: str, content: str, *, modality: InputModality = InputModality.TEXT) -> "ChatMessage":
        return cls(
            id=new_id("msg"), session_id=session_id, role=TurnRole.USER,
            content=content, modality=modality, status=MessageStatus.COMPLETE,
        )

    @classmethod
    def assistant_message(cls, session_id: str, content: str) -> "ChatMessage":
        return cls(
            id=new_id("msg"), session_id=session_id, role=TurnRole.ASSISTANT,
            content=content, status=MessageStatus.COMPLETE,
        )

    @classmethod
    def assistant_placeholder(cls, session_id: str) -> "ChatMessage":
        """The "SAM is thinking" message: created immediately so the UI
        has a message id to attach a typing indicator to, then mutated
        in place once Brain.think() resolves (see chat.runtime).
        """
        return cls(
            id=new_id("msg"), session_id=session_id, role=TurnRole.ASSISTANT,
            content="", status=MessageStatus.THINKING,
        )

    @classmethod
    def system_message(cls, session_id: str, content: str) -> "ChatMessage":
        return cls(
            id=new_id("msg"), session_id=session_id, role=TurnRole.SYSTEM,
            content=content, status=MessageStatus.COMPLETE,
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "sessionId": self.session_id,
            "role": self.role.value,
            "content": self.content,
            "modality": self.modality.value,
            "status": self.status.value,
            "createdAt": self.created_at,
            "error": self.error,
            "attachments": self.attachments,
            "thought": self.thought,
            "thoughtSteps": self.thought_steps,
            "durationS": self.duration_s,
        }


@dataclass(slots=True)
class Conversation:
    """One conversation's worth of ChatMessages, owned by the Session
    Manager. Distinct from a Session (runtime.models.session.Session):
    a session is a connection/identity context; a conversation is the
    message history within it. Kept 1:1 today (one conversation per
    session) but split out because the spec's "handle multiple
    conversations" requirement is a conversation-level concern, not a
    session-level one, and collapsing them would make that requirement
    unimplementable later without a model change.
    """
    id: str
    session_id: str
    title: str = "New Conversation"
    messages: list[ChatMessage] = field(default_factory=list)
    created_at: float = field(default_factory=now)
    updated_at: float = field(default_factory=now)

    def append(self, message: ChatMessage) -> None:
        self.messages.append(message)
        self.updated_at = now()

    def history_for_display(self) -> list[dict]:
        return [m.to_dict() for m in self.messages]
