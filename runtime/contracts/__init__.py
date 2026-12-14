from __future__ import annotations

from .compat import patch_brain_bus
from .knowledge_graph import get_knowledge_graph_instance, get_knowledge_graph_safe
from .memory import ConversationContextProvider, RecallResult
from .application import (
    ApplicationCompositionLike,
    RuntimeComponentMissingError,
    get_brain_instance,
    get_memory_instance,
    get_event_bus_instance,
    get_component_health,
    get_presentation_push_api,
)
from .speech import NullSpeechEngine, SpeechEngine, SynthesisResult, TranscriptionResult

__all__ = [
    "patch_brain_bus",
    "get_knowledge_graph_instance", "get_knowledge_graph_safe",
    "ConversationContextProvider", "RecallResult",
    "ApplicationCompositionLike", "RuntimeComponentMissingError",
    "get_brain_instance", "get_memory_instance", "get_event_bus_instance",
    "get_component_health", "get_presentation_push_api",
    "NullSpeechEngine", "SpeechEngine", "SynthesisResult", "TranscriptionResult",
]
