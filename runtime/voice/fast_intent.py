"""
Fast-path intent matching for voice commands that should execute
immediately, without waiting on Brain.think() (i.e. without an LLM call
in the loop at all).

This module only recognizes a small, deliberately narrow set of
unambiguous transport-control and app-control phrasings. Anything that
doesn't match falls through to the normal Brain pipeline exactly as
before -- this is a *reflex*, not a replacement for real language
understanding. False positives here would mean SAM does the wrong
thing to your media/apps without you asking a Brain-graded question
first, so patterns are intentionally conservative (mostly anchored to
the start of the utterance) rather than exhaustive.

The matched Signal is handed to ReflexEngine (see
application/composition/reflexes/media_reflexes.py for the reflexes
registered against these exact signal types), which executes it via
ActuationCore in a fraction of the time an LLM round trip would take.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Optional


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
    (_bare(r"\bstop\s+(?:the\s+)?(?:video|music|song|playback|player)\b"), "voice.intent.media_stop", "Stopped."),
    (_bare(r"\b(?:skip(?:\s+to\s+next)?|next\s+(?:track|song|video))\b"), "voice.intent.media_next", "Skipping."),
    (_bare(r"\b(?:previous\s+(?:track|song|video)|go\s+back\s+a\s+track|last\s+(?:track|song))\b"), "voice.intent.media_previous", "Going back."),
    (_bare(r"\b(?:volume\s+up|turn\s+(?:it|the\s+volume)\s+up|louder)\b"), "voice.intent.media_volume_up", "Turning it up."),
    (_bare(r"\b(?:volume\s+down|turn\s+(?:it|the\s+volume)\s+down|quieter|lower\s+the\s+volume)\b"), "voice.intent.media_volume_down", "Turning it down."),
    (_bare(r"\b(?:un)?mute\b"), "voice.intent.media_mute", "Muted."),
]

_APP_INTENTS: list[tuple["re.Pattern", str, str]] = [
    (_leading(r"(?:open|launch|start)\s+(.+)$"), "voice.intent.open_application", "Opening {name}."),
    (_leading(r"(?:close|quit|exit)\s+(.+)$"), "voice.intent.close_application", "Closing {name}."),
    (_leading(r"(?:switch\s+to|focus(?:\s+on)?|bring\s+up)\s+(.+)$"), "voice.intent.focus_application", "Switching to {name}."),
]


def match_fast_intent(text: str) -> Optional[FastIntentMatch]:
    """Returns a FastIntentMatch if `text` is an unambiguous media/app
    control command, else None (meaning: send it to the Brain as
    normal)."""
    if not text or not text.strip():
        return None
    stripped = text.strip()

    for pattern, signal_type, confirmation in _NO_PARAM_INTENTS:
        if pattern.search(stripped):
            return FastIntentMatch(signal_type=signal_type, params={}, confirmation=confirmation)

    for pattern, signal_type, confirmation_template in _APP_INTENTS:
        m = pattern.match(stripped)
        if m:
            name = m.group(1).strip().rstrip(".!?").strip()
            if not name:
                continue
            return FastIntentMatch(
                signal_type=signal_type,
                params={"name": name},
                confirmation=confirmation_template.format(name=name),
            )

    return None


def build_signal(match: FastIntentMatch, *, source_id: str = "voice"):
    """Builds the reflex_engine Signal for this match. Imported lazily
    so runtime/voice never has a hard import-time dependency on the
    reflex engine being on sys.path in configurations that don't
    use it."""
    import time as _time
    from reflex_engine import Signal, SignalPriority

    return Signal(
        id=str(uuid.uuid4()),
        type=match.signal_type,
        priority=SignalPriority.NORMAL,
        payload={},
        timestamp=_time.time() * 1000.0,
        context={"params": match.params},
        source_component=source_id,
    )
