from __future__ import annotations

import hashlib
import json

from ..models.perception_signal import PerceptionSignal


class ChangeDetector:
    """
    Detects meaningful state transitions by comparing incoming signals
    to the last known state for each (module, signal_type) pair.

    A signal is considered a change if its content fingerprint differs
    from the previously seen fingerprint for that channel.

    The ChangeDetector does not decide whether a change is important.
    It only determines whether perception has shifted.
    """

    def __init__(self, history_size: int = 256) -> None:
        self._last_fingerprints: dict[str, str] = {}
        self._history_size = history_size

    def is_change(self, signal: PerceptionSignal) -> bool:
        """
        Returns True if this signal represents a new state.
        Returns False if the state is identical to the last observation.
        """
        channel = f"{signal.source_module}:{signal.signal_type}"
        fingerprint = self._fingerprint(signal.raw_data)

        if self._last_fingerprints.get(channel) == fingerprint:
            return False

        self._last_fingerprints[channel] = fingerprint
        self._evict_if_needed()
        return True

    def reset_channel(self, module_id: str, signal_type: str) -> None:
        """Force the next signal on a channel to be treated as a change."""
        channel = f"{module_id}:{signal_type}"
        self._last_fingerprints.pop(channel, None)

    def _fingerprint(self, data: object) -> str:
        try:
            serialized = json.dumps(data, sort_keys=True, default=str)
        except (TypeError, ValueError):
            serialized = repr(data)
        return hashlib.md5(serialized.encode(), usedforsecurity=False).hexdigest()

    def _evict_if_needed(self) -> None:
        # Evict oldest entry when capacity is exceeded.
        if len(self._last_fingerprints) > self._history_size:
            oldest_key = next(iter(self._last_fingerprints))
            del self._last_fingerprints[oldest_key]
