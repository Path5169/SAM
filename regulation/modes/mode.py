"""Operating modes the application can occupy. Modes are an emergent readout of
signal state, not independently set: see ModeManager."""
from enum import Enum


class Mode(Enum):
    NORMAL = "normal"
    FOCUSED = "focused"
    ALERT = "alert"
    CAUTIOUS = "cautious"
    EXPLORATORY = "exploratory"
    RECOVERY = "recovery"
    LOW_ACTIVITY = "low_activity"
    HIGH_LOAD = "high_load"


# Used to resolve conflicts when multiple modes qualify in the same tick.
# Higher value wins.
MODE_PRIORITY: dict[Mode, int] = {
    Mode.RECOVERY: 90,
    Mode.ALERT: 80,
    Mode.CAUTIOUS: 70,
    Mode.HIGH_LOAD: 60,
    Mode.FOCUSED: 50,
    Mode.EXPLORATORY: 40,
    Mode.LOW_ACTIVITY: 20,
    Mode.NORMAL: 0,
}
