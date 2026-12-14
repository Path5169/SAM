"""runtime.orchestrator.context: RuntimeContext, the one object that
holds every live runtime subsystem plus the live ApplicationComposition.
Built once by bootstrap.start_runtime(); passed by reference to
ui_bridge/chat/voice/diagnostics rather than each subsystem reaching
into globals.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..chat.runtime import ChatRuntime
from ..contracts.application import ApplicationCompositionLike
from ..events.bridge_events import EventBusEventBridge
from ..events.router import EventRouter
from ..session.manager import SessionManager
from ..voice.runtime import VoiceRuntime

if TYPE_CHECKING:  # import only for type hints -- avoids a runtime
    # circular import (watchdog.py takes a RuntimeContext as an argument)
    from ..diagnostics.watchdog import ComponentWatchdog


@dataclass
class RuntimeContext:
    application: ApplicationCompositionLike
    sessions: SessionManager
    router: EventRouter
    chat: ChatRuntime
    voice_runtime: VoiceRuntime | None
    event_bridge: EventBusEventBridge | None
    started_at: float = field(default_factory=time.time)
    running: bool = False
    # Set only when start_runtime(enable_server_microphone_attention=True)
    # actually attached a real backend (runtime.voice.server_audio.
    # SoundDeviceAuditoryBackend) -- tracked here so stop_runtime() can
    # release the underlying sounddevice stream explicitly, since
    # perception.modules.auditory.AuditoryModule's own stop() (called
    # by PerceptionCore.shutdown() during the application's normal teardown)
    # has no knowledge of the backend object's close() method to call it.
    server_microphone_backend: object | None = None
    server_microphone_listener: object | None = None
    screen_awareness: object | None = None
    background_work: object | None = None
    ambient_jarvis: object | None = None
    effort_policy: object | None = None
    # Definitive Architecture Core Subsystems
    model_gateway: object | None = None
    memory_manager: object | None = None
    task_engine: object | None = None
    cognitive_coordinator: object | None = None
    permission_engine: object | None = None
    specialist_manager: object | None = None
    integration_manager: object | None = None
    notification_engine: object | None = None
    cognitive_tracker: object | None = None
    skill_crystallizer: object | None = None
    snip_hotkey_listener: object | None = None
    native_runtime: object | None = None
    # Set by bootstrap.start_runtime() once the watchdog is attached;
    # None only if construction happens outside start_runtime() (e.g.
    # some unit tests build a RuntimeContext directly).
    watchdog: "ComponentWatchdog | None" = None

    @property
    def knowledge_graph(self):
        """Convenience accessor: live KnowledgeGraphService or None."""
        return getattr(self.application, "knowledge_graph", None)

    @property
    def kams_controller(self):
        """Convenience accessor: live KAMSController or None."""
        return getattr(self.application, "kams_controller", None)
