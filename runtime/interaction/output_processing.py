"""runtime.interaction.output_processing: shapes what Brain.think()
returns into the outputs the spec asks for (text responses, voice
responses, notifications, status updates).

Brain.think() returns `str | None` -- a plain string, or None if
prediction.should_proceed() rejected the plan before acting (see
brain/brain.py's think(): the low-confidence fallback path returns a
string too, so None in practice only happens if .output ends up falsy
on a successful ActionResult). OutputEvent normalizes both cases into
one shape so chat/voice/ui_bridge don't each need to special-case
None.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ..models.identifiers import new_id, now


class OutputKind(str, Enum):
    TEXT_RESPONSE = "text_response"
    VOICE_RESPONSE = "voice_response"
    NOTIFICATION = "notification"
    STATUS_UPDATE = "status_update"


@dataclass(slots=True)
class OutputEvent:
    id: str
    session_id: str
    kind: OutputKind
    text: str
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=now)


def from_brain_response(session_id: str, response: str | None, *, voice: bool = False) -> OutputEvent:
    """response is exactly what `await brain.think(...)` returned --
    no reformatting of Brain's own output text, only wrapping.
    """
    text = response if response else "[SAM] No response was produced for that input."
    fell_back = response is None
    return OutputEvent(
        id=new_id("output"),
        session_id=session_id,
        kind=OutputKind.VOICE_RESPONSE if voice else OutputKind.TEXT_RESPONSE,
        text=text,
        metadata={"brain_returned_none": fell_back},
    )


def from_image_generation(session_id: str, prompt: str, model_id: str, images_b64: "list[str]") -> OutputEvent:
    """Wraps a successful ModelGateway.generate_image() result the same
    way from_brain_response() wraps a text turn -- see
    runtime.chat.runtime._handle_input's TaskType.IMAGE_GENERATION
    branch. Images travel in metadata (OutputEvent.text stays a short,
    human-readable caption) so this needs no OutputEvent schema change;
    the UI reads metadata["images"] the same way it already reads any
    other metadata this module produces.
    """
    count = len(images_b64)
    caption = f"Generated {count} image{'s' if count != 1 else ''} with {model_id}."
    return OutputEvent(
        id=new_id("output"),
        session_id=session_id,
        kind=OutputKind.TEXT_RESPONSE,
        text=caption,
        metadata={"generated": "image", "model_id": model_id, "prompt": prompt, "images": images_b64},
    )


def image_generation_failed(session_id: str, prompt: str, detail: str) -> OutputEvent:
    """Mirrors _fail_placeholder()'s shape for the image branch --
    image generation failing (no installed model, adapter unreachable,
    etc.) is real application data the user should see, not a silent
    swallow back to a text answer that never addresses what they asked
    for."""
    return notification(
        session_id,
        f"Image generation failed: {detail}",
        level="error",
    )


def notification(session_id: str, text: str, *, level: str = "info") -> OutputEvent:
    return OutputEvent(
        id=new_id("output"), session_id=session_id, kind=OutputKind.NOTIFICATION,
        text=text, metadata={"level": level},
    )


def status_update(session_id: str, text: str, *, status: dict | None = None) -> OutputEvent:
    return OutputEvent(
        id=new_id("output"), session_id=session_id, kind=OutputKind.STATUS_UPDATE,
        text=text, metadata=status or {},
    )
