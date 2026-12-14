"""intelligence/gateway/schemas.py

Unified inference request and result types for SAM's ModelGateway.

Every LLM inference path in SAM — Brain chat, agent tool calls, coding
specialist, ProgrammingCortex — converges on these types. They are the
lingua franca between callers (who care about *what* they want) and
backends (who care about *how* to run a model).

Design: dataclasses only, no imports from brain/ or agent_system/,
no I/O. This module is a dependency leaf.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class InferenceRole(str, Enum):
    """Why the caller is asking for inference — determines model routing."""
    CHAT = "chat"           # conversational response
    TOOL = "tool"           # tool-aware agent reasoning
    CODING = "coding"       # code generation / analysis
    PLANNING = "planning"   # task decomposition and planning
    ANALYSIS = "analysis"   # document/code analysis
    EMBEDDING = "embedding" # text -> vector
    VISION = "vision"       # image understanding
    EVALUATION = "evaluation"  # isolated testing, evaluation, and benchmarking
    STT = "stt"             # speech to text
    TTS = "tts"             # text to speech


class InferenceStatus(str, Enum):
    SUCCESS = "success"
    TIMEOUT = "timeout"
    MODEL_UNAVAILABLE = "model_unavailable"
    VRAM_EXCEEDED = "vram_exceeded"
    ERROR = "error"


@dataclass
class InferenceRequest:
    """A single inference request to the ModelGateway.
    
    Callers fill in what they need; the gateway decides which model,
    manages resources, and returns an InferenceResult.
    """
    # What to generate
    system_prompt: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    
    # Routing hints
    role: InferenceRole = InferenceRole.CHAT
    preferred_model: str | None = None     # e.g. "qwen2.5:7b"
    
    # Generation parameters
    temperature: float | None = None
    max_tokens: int | None = None
    json_mode: bool = False
    stream: bool = False
    
    # Tool use (for TOOL role)
    tool_schemas: list[dict[str, Any]] | None = None
    
    # Resource constraints
    timeout_seconds: float = 120.0
    
    # Tracing
    correlation_id: str | None = None
    caller: str = ""    # e.g. "brain.executive", "agent_system.planner"
    
    # Additional backend-specific options
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallResult:
    """A tool call the model wants to make."""
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class InferenceResult:
    """The gateway's response to an InferenceRequest."""
    status: InferenceStatus = InferenceStatus.SUCCESS
    
    # Content (at least one populated on success)
    text: str | None = None
    tool_calls: list[ToolCallResult] = field(default_factory=list)
    
    # Metadata
    model_id: str = ""
    role: InferenceRole = InferenceRole.CHAT
    tokens_in: int | None = None
    tokens_out: int | None = None
    duration_seconds: float = 0.0
    
    # Error info
    error: str | None = None
    
    # Raw backend response for debugging
    raw: Any = None

    # Fallback and provenance metadata
    fallback_from: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
