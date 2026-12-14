"""runtime.interaction.input_processing: normalizes text, voice
transcripts, and commands into one InputEvent shape before anything
reaches Brain.

Brain.think(user_input: str, role: str = "user") only accepts a flat
string -- it has no concept of "this came from voice" or "this is a
slash command" (see brain/brain.py; the only branching Brain itself
does on input is none -- think() treats every call identically). The
normalization this module does is therefore entirely runtime's job:
decide whether a command should short-circuit before Brain ever sees
it (e.g. "/clear", a runtime-only operation with nothing for Brain to
do), and otherwise produce the plain string Brain's real signature
expects.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..models.identifiers import InputModality, new_id, now


@dataclass
class InputEvent:
    id: str
    session_id: str
    modality: InputModality
    raw: str
    is_command: bool = False
    command_name: str | None = None
    command_args: str = ""
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=now)

    @property
    def args(self) -> str:
        """Alias for command_args: the text after the command name."""
        return self.command_args


# Runtime-level commands: handled entirely by runtime.chat/runtime.voice,
# never sent to Brain.think(). Anything not in this set that starts
# with "/" is still passed through to Brain as ordinary text -- SAM's
# own Executive/Planner may have its own notion of commands, and
# runtime must not pre-empt that by treating every leading "/" as its
# own.
RUNTIME_COMMANDS = {"/clear", "/new", "/history", "/status", "/help", "/kg", "/learn", "/consolidate", "/progress", "/test"}


def normalize_text(session_id: str, raw: str) -> InputEvent:
    stripped = raw.strip()
    is_command = False
    command_name = None
    command_args = ""

    first_token = stripped.split(" ", 1)[0] if stripped else ""
    if first_token in RUNTIME_COMMANDS:
        is_command = True
        command_name = first_token
        command_args = stripped[len(first_token):].strip()

    return InputEvent(
        id=new_id("input"),
        session_id=session_id,
        modality=InputModality.TEXT,
        raw=stripped,
        is_command=is_command,
        command_name=command_name,
        command_args=command_args,
    )


def normalize_voice_transcript(session_id: str, transcript: str, *, confidence: float | None = None) -> InputEvent:
    event = normalize_text(session_id, transcript)
    event.modality = InputModality.VOICE
    event.metadata["confidence"] = confidence
    return event
