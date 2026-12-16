"""
Fast-path intent matching for voice commands that should execute
immediately, without waiting on Brain.think() (i.e. without an LLM call
in the loop at all).

This module only recognizes a small, deliberately narrow set of
unambiguous transport-control and app-control phrasings. Anything that
doesn't match falls through to the normal Brain pipeline exactly as
before -- this is a *reflex*, not a replacement for real language
understanding. False positives here mean SAM does the wrong thing to
your media/apps without a Brain-graded question first, so matching is
conservative: short utterances only, and app names are length-limited
so a long sentence that merely starts with "open" is left to the Brain.

Execution (see runtime.voice.runtime.VoiceRuntime._try_fast_intent):
a match is resolved to a real tool in the live ToolRegistry via
resolve_tool_call() and invoked through registry.invoke(), i.e. through
the same permission/approval path as every other tool. The spoken
confirmation is only used after that call succeeds; any failure or
denial falls back to the Brain.

Intents with no real tool behind them (media "stop", window "focus")
are intentionally not matched, so they go to the Brain instead of
being acknowledged and silently not done.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# Bare (unanchored) phrases such as "pause" or "mute" appear inside
# ordinary sentences ("I need to pause and think about this"). Only
# treat them as commands when the whole utterance is short.
MAX_BARE_WORDS = 6
# "open the pull request and summarise it" is a request for the Brain,
# not an application name.
MAX_APP_NAME_WORDS = 4


@dataclass(frozen=True)
class FastIntentMatch:
    signal_type: str
    params: dict
    confirmation: str


def _bare(pattern: str) -> "re.Pattern":
    return re.compile(pattern, re.IGNORECASE)


def _leading(pattern: str) -> "re.Pattern":
    """Anchored to the start of the utterance (after optional filler
    like 'hey sam' / 'sam' / punctuation), to keep app open/close
    matching low-risk."""
    return re.compile(r"^\s*(?:hey\s+)?(?:sam[,:]?\s+)?" + pattern, re.IGNORECASE)


# Order matters: first match wins.
_NO_PARAM_INTENTS: list[tuple["re.Pattern", str, str]] = [
    (_bare(r"\b(?:un)?pause\b"), "voice.intent.media_play_pause", "Done."),
    (_bare(r"^\s*(?:hey\s+)?(?:sam[,:]?\s+)?play\s*$"), "voice.intent.media_play_pause", "Playing."),
    (_bare(r"\bresume\s+(?:the\s+)?(?:video|music|song|playback|player)\b"), "voice.intent.media_play_pause", "Resuming."),
    (_bare(r"\b(?:skip(?:\s+to\s+next)?|next\s+(?:track|song|video))\b"), "voice.intent.media_next", "Skipping."),
    (_bare(r"\b(?:previous\s+(?:track|song|video)|go\s+back\s+a\s+track|last\s+(?:track|song))\b"), "voice.intent.media_previous", "Going back."),
    (_bare(r"\b(?:volume\s+up|turn\s+(?:it|the\s+volume)\s+up|louder)\b"), "voice.intent.media_volume_up", "Turning it up."),
    (_bare(r"\b(?:volume\s+down|turn\s+(?:it|the\s+volume)\s+down|quieter|lower\s+the\s+volume)\b"), "voice.intent.media_volume_down", "Turning it down."),
    # The Windows mute key is a toggle, so the confirmation must not claim a direction.
    (_bare(r"\b(?:un)?mute\b"), "voice.intent.media_mute", "Toggled mute."),
]

_APP_INTENTS: list[tuple["re.Pattern", str, str]] = [
    (_leading(r"(?:open|launch|start)\s+(.+)$"), "voice.intent.open_application", "Opening {name}."),
    (_leading(r"(?:close|quit|exit)\s+(.+)$"), "voice.intent.close_application", "Closing {name}."),
]

# signal_type -> argument for the live "desktop.media_control" tool.
_MEDIA_ACTIONS: dict[str, str] = {
    "voice.intent.media_play_pause": "playpause",
    "voice.intent.media_next": "nexttrack",
    "voice.intent.media_previous": "prevtrack",
    "voice.intent.media_volume_up": "volumeup",
    "voice.intent.media_volume_down": "volumedown",
    "voice.intent.media_mute": "volumemute",
}

# signal_type -> live app-control tool (takes {"app": <name>}).
_APP_TOOLS: dict[str, str] = {
    "voice.intent.open_application": "desktop.open_app",
    "voice.intent.close_application": "desktop.close_app",
}


def match_fast_intent(text: str) -> Optional[FastIntentMatch]:
    """Returns a FastIntentMatch if `text` is an unambiguous media/app
    control command, else None (meaning: send it to the Brain as
    normal)."""
    if not text or not text.strip():
        return None
    stripped = text.strip()

    if len(stripped.split()) <= MAX_BARE_WORDS:
        for pattern, signal_type, confirmation in _NO_PARAM_INTENTS:
            if pattern.search(stripped):
                return FastIntentMatch(signal_type=signal_type, params={}, confirmation=confirmation)

    for pattern, signal_type, confirmation_template in _APP_INTENTS:
        m = pattern.match(stripped)
        if m:
            name = m.group(1).strip().rstrip(".!?").strip()
            if not name or len(name.split()) > MAX_APP_NAME_WORDS:
                continue
            return FastIntentMatch(
                signal_type=signal_type,
                params={"name": name},
                confirmation=confirmation_template.format(name=name),
            )

    return None


def resolve_tool_call(match: FastIntentMatch) -> Optional[tuple[str, dict]]:
    """Maps a match to (tool_name, kwargs) for the live ToolRegistry, or
    None if no real tool backs this intent."""
    action = _MEDIA_ACTIONS.get(match.signal_type)
    if action is not None:
        return "desktop.media_control", {"action": action}
    tool = _APP_TOOLS.get(match.signal_type)
    name = (match.params or {}).get("name")
    if tool is not None and name:
        return tool, {"app": name}
    return None
