"""runtime.models.events: the one envelope type every runtime event --
input from the user, output to the user, and forwarded application
telemetry -- is carried in.

Distinct from event_bus.events.event.Event (the application's
internal wire format, used between components on the real bus) and from
brain.bus.cognitive_bus.CognitiveEvent (Brain's own internal
region-to-region format). RuntimeEvent is a third, deliberately
separate envelope -- not because the application's own event types are
inadequate, but because runtime events include kinds
(UI_STATE, CONNECTION_*) that have no component-side meaning at all, and
because coupling the UI Bridge's wire format to event_bus.Event's
shape would mean an EventBus internal change could break every
connected browser tab. runtime.events.bridge_events translates in the
other direction (application domain events -> RuntimeEvent) at the one
seam where that coupling is intentional.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .identifiers import new_id, now


class RuntimeEventKind(str, Enum):
    # Input, user -> runtime -> Brain
    INPUT_RECEIVED = "input_received"

    # Chat lifecycle
    MESSAGE_CREATED = "message_created"
    MESSAGE_UPDATED = "message_updated"

    # Brain telemetry (forwarded from the real EventBus's
    # "brain" channel -- see communication/events.py's BrainEvent in
    # the existing integration package)
    THOUGHT_STARTED = "thought_started"
    THOUGHT_PROGRESS = "thought_progress"
    THOUGHT_COMPLETE = "thought_complete"
    THOUGHT_FAILED = "thought_failed"

    # Memory telemetry (forwarded from the "memory" channel)
    MEMORY_EVENT = "memory_event"

    # Voice
    VOICE_STATE_CHANGED = "voice_state_changed"
    VOICE_TRANSCRIPT = "voice_transcript"
    VOICE_INTERRUPTED = "voice_interrupted"
    # Carries synthesized TTS audio (base64 + mime type) out to a
    # browser client for playback. Added alongside
    # VoiceRuntime.speak() publishing it -- previously synthesize()'s
    # audio_bytes were computed and returned to the caller but never
    # placed on the router, so a connected browser had no way to
    # receive them at all (see runtime/voice/runtime.py speak()).
    VOICE_AUDIO = "voice_audio"
    CONVERSATION_STARTED = "conversation_started"
    CONVERSATION_ENDED = "conversation_ended"

    # Application / runtime health
    COMPONENT_HEALTH = "component_health"
    RUNTIME_STATUS = "runtime_status"

    # Watchdog: process-wide failure/incident feed (see
    # runtime.diagnostics.watchdog). Distinct from COMPONENT_HEALTH -- that
    # kind carries a specific component's status; WATCHDOG_ALERT carries an
    # incident that may not be cleanly attributable to one component (e.g.
    # a warning/error logged anywhere in the process via the standard
    # `logging` module).
    WATCHDOG_ALERT = "watchdog_alert"

    # Connection lifecycle (UI Bridge only)
    CONNECTION_OPENED = "connection_opened"
    CONNECTION_CLOSED = "connection_closed"

    # A paired companion device (e.g. the phone client) reporting something
    # that happened on it -- an incoming call, an SMS/notification, connectivity
    # change. SAM does not generate these; a spoke device does. See
    # runtime.ui_bridge.connection.ConnectionHandler._handle_device_event.
    DEVICE_EVENT = "device_event"

    # Generic, for anything diagnostics wants to surface that doesn't
    # warrant its own kind yet
    NOTICE = "notice"

    # Activity & Task Telemetry
    ACTIVITY = "activity"
    INTELLIGENCE_EVENT = "intelligence_event"
    NOTIFICATION = "notification"


@dataclass(slots=True)
class RuntimeEvent:
    kind: RuntimeEventKind
    session_id: str | None
    payload: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: new_id("evt"))
    created_at: float = field(default_factory=now)
    source: str = "runtime"
    correlation_id: str | None = None
    task_id: str | None = None
    trust_level: str = "system"
    processing_status: str = "pending"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "sessionId": self.session_id,
            "payload": self.payload,
            "createdAt": self.created_at,
            "source": self.source,
            "correlationId": self.correlation_id,
            "taskId": self.task_id,
            "trustLevel": self.trust_level,
            "processingStatus": self.processing_status,
        }
