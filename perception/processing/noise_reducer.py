from __future__ import annotations

import time
from collections import defaultdict

from ..models.perception_signal import PerceptionSignal

# Per-signal-type minimum intervals between accepted signals (seconds).
# These are structural limits on signal rate, not semantic filters.
# A signal arriving faster than its debounce threshold is suppressed.
_DEBOUNCE_INTERVALS: dict[str, float] = {
    "screen_frame":     0.033,   # max ~30fps
    "mouse_move":       0.016,   # max ~60fps
    "key_press":        0.05,    # suppress rapid repeat
    "key_release":      0.05,
    "clipboard_change": 0.2,     # clipboard bursts are common
    "audio_chunk":      0.0,     # no debounce: audio is already chunked
    "window_focus":     0.1,     # rapid window switching noise
}
_DEFAULT_DEBOUNCE = 0.0


class NoiseReducer:
    """
    Suppresses high-frequency and redundant signals before change detection.

    Two mechanisms:
    1. Debouncing: signals arriving faster than a per-type interval are dropped.
    2. Future: stability thresholds for sensor jitter (e.g. mouse drift).

    The NoiseReducer does not filter by semantic content.
    It only limits signal rate to what the pipeline can meaningfully process.
    """

    def __init__(self) -> None:
        self._last_accepted: dict[str, float] = defaultdict(float)

    def should_suppress(self, signal: PerceptionSignal) -> bool:
        """
        Returns True if the signal should be dropped due to noise/debounce.
        Returns False if the signal should proceed to change detection.
        """
        interval = _DEBOUNCE_INTERVALS.get(signal.signal_type, _DEFAULT_DEBOUNCE)
        if interval == 0.0:
            return False

        channel = f"{signal.source_module}:{signal.signal_type}"
        now = time.monotonic()

        if now - self._last_accepted[channel] < interval:
            return True

        self._last_accepted[channel] = now
        return False
