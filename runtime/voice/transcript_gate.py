"""runtime.voice.transcript_gate: decide whether a microphone transcript is
really a command addressed to SAM.

Why this exists
---------------
Without a real keyword-spotting model (Porcupine / openWakeWord) the wake
"word" is only a loudness threshold, so a cough, a TV, or a keyboard clack
opens the listening window. Whisper then "transcribes" the noise into
plausible English ("Thank you.", "I'm going to do that.") and SAM answers it.

This gate runs on the *transcript*, after STT, and only for the always-on
server-mic path. It is deliberately conservative and fully configurable:

  SAM_VOICE_REQUIRE_WAKE_WORD   default 1   wake-word mode requires the wake
                                            word inside the utterance
  SAM_VOICE_MIN_CONFIDENCE      default 0.35  drop transcripts below this
  SAM_VOICE_MIN_WORDS           default 2   (short control words still pass)

Set SAM_VOICE_REQUIRE_WAKE_WORD=0 to keep the old behaviour of accepting any
clear speech after a loudness trigger.
"""
from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass

# Whisper hallucinates these on silence / noise.
_HALLUCINATIONS = {
    "thank you", "thanks", "thank you very much", "thanks for watching",
    "thank you for watching", "please subscribe", "bye", "bye bye", "goodbye",
    "you", "okay", "ok", "yeah", "yes", "no", "hmm", "uh", "um", "huh", "oh",
    "so", "the", "and", "i", "music", "applause", "laughter", "silence",
}
_SHORT_COMMANDS = {
    "pause", "play", "resume", "stop", "next", "previous", "mute", "unmute",
    "louder", "quieter", "cancel",
}
_WAKE_PREFIX = {"hey", "hi", "hello", "ok", "okay", "yo"}


@dataclass(frozen=True)
class GateResult:
    accepted: bool
    text: str          # command text to forward (wake word removed)
    reason: str        # why it was accepted / rejected (for logs)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _is_wake_token(word: str, target: str) -> bool:
    return word == target or difflib.SequenceMatcher(None, word, target).ratio() >= 0.75


def strip_wake_word(text: str, wake_word: str) -> tuple[bool, str]:
    """Return (found, remaining_text). The wake word counts only when it
    appears among the first few words ("Sam, ...", "Hey Sam ...",
    "please Sam ...")."""
    target = (_words(wake_word) or ["sam"])[-1]
    tokens = list(re.finditer(r"[A-Za-z0-9']+", text))
    for idx, m in enumerate(tokens[:5]):
        if not _is_wake_token(m.group(0).lower(), target):
            continue
        start = m.start()
        # also swallow a directly preceding "hey"/"ok"
        if idx > 0 and tokens[idx - 1].group(0).lower() in _WAKE_PREFIX:
            start = tokens[idx - 1].start()
        rest = (text[:start] + " " + text[m.end():]).strip(" \t,.:;!?-")
        return True, re.sub(r"\s{2,}", " ", rest)
    return False, text


def _is_repetition_loop(text: str) -> bool:
    sentences = [s.strip().lower() for s in re.split(r"[.!?]+", text) if s.strip()]
    return len(sentences) >= 3 and len(set(sentences)) == 1


def evaluate(text: str, confidence: float | None, *, wake_mode: bool, wake_word: str) -> GateResult:
    text = (text or "").strip()
    if not text:
        return GateResult(False, "", "empty transcript")

    cleaned = text
    if wake_mode and _env_flag("SAM_VOICE_REQUIRE_WAKE_WORD", True):
        found, cleaned = strip_wake_word(text, wake_word)
        if not found:
            return GateResult(False, text, f"wake word {wake_word!r} not heard")
        if not cleaned:
            return GateResult(False, "", "wake word only, no command")

    min_conf = _env_float("SAM_VOICE_MIN_CONFIDENCE", 0.35)
    if confidence is not None and confidence < min_conf:
        return GateResult(False, cleaned, f"low STT confidence {confidence:.2f} < {min_conf:.2f}")

    words = _words(cleaned)
    if not words:
        return GateResult(False, "", "no words")
    joined = " ".join(words)
    if joined in _HALLUCINATIONS:
        return GateResult(False, cleaned, "likely STT hallucination on noise")
    if _is_repetition_loop(cleaned):
        return GateResult(False, cleaned, "repetition loop (STT hallucination)")
    min_words = int(_env_float("SAM_VOICE_MIN_WORDS", 2))
    if len(words) < min_words and joined not in _SHORT_COMMANDS:
        return GateResult(False, cleaned, f"too short ({len(words)} word)")
    return GateResult(True, cleaned, "accepted")
