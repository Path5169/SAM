"""intelligence/gateway/model_gateway.py

The Unified Model Gateway — SAM's single authority for all local model inference.

Every inference request in SAM must pass through this gateway. It owns:
  - Model discovery and registration
  - Hardware resource monitoring (VRAM/RAM budgets)
  - Model routing (role -> model selection)
  - Sequential model loading/unloading for 6GB VRAM
  - Inference queue management
  - Timeout, retry, and fallback
  - Usage telemetry

This does NOT replace the existing core/model_orchestrator infrastructure.
It EXTENDS the existing ModelGateway class by composition, delegating
resource management to ResourceManager, lifecycle to ModelLifecycleManager,
and routing to TaskRouter — all of which already exist. What this adds
is the unified generate() entry point and the adapter layer that lets
both brain/llm_bridge.py callers and agent_system/llm_bridge_v2.py
callers converge on one path.

Hardware context: RTX 4050 Laptop (6GB VRAM), 24GB RAM.
Only ONE large model can be GPU-resident at a time.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .schemas import (
    InferenceRequest,
    InferenceResult,
    InferenceRole,
    InferenceStatus,
    ToolCallResult,
)

_log = logging.getLogger("sam.intelligence.gateway")

# Default Ollama host
_OLLAMA_HOST = os.environ.get("SAM_LLM_BASE_URL", "http://localhost:11434/v1")
_DEFAULT_MODEL = os.environ.get("SAM_LLM_MODEL", "qwen2.5:7b")
_CODING_MODEL = os.environ.get("SAM_PC_LLM_MODEL", "deepseek-coder-v2:latest")
_FALLBACK_MODEL = os.environ.get("SAM_FALLBACK_MODEL", "qwen2.5:3b-instruct")

LLMCaller = Callable[[str, list[dict]], Awaitable[str]]


@dataclass
class ModelSlot:
    """Runtime state for one registered model."""
    model_id: str
    ollama_name: str            # e.g. "qwen2.5:7b"
    roles: frozenset[InferenceRole]
    estimated_vram_mb: float
    priority: int = 0           # higher = preferred
    is_resident: bool = False
    last_used: float = 0.0
    call_count: int = 0
    total_tokens: int = 0
    errors: int = 0
    # Set by the gateway when this model's caller is built
    _caller: LLMCaller | None = field(default=None, repr=False)


_GPU_INTENSIVE_APPS = frozenset({
    "robloxplayerbeta.exe",
    "robloxstudiobeta.exe",
    "blender.exe",
    "valorant.exe",
    "cs2.exe",
    "eldenring.exe",
    "cyberpunk2077.exe",
})


@dataclass(frozen=True)
class ScheduleDecision:
    """Multi-factor scheduling decision for a model inference request."""
    allow: bool
    defer_reason: str | None = None
    estimated_switch_cost_s: float = 0.0
    gpu_intensive_apps: tuple[str, ...] = ()


class ResourceBudget:
    """Multi-factor Resource & Model Scheduler for RTX 4050 (6GB VRAM, 24GB RAM)."""
    
    def __init__(self, vram_total_mb: float = 6144.0, ram_total_mb: float = 24576.0, read_live: bool = True):
        self.vram_total_mb = vram_total_mb
        self.ram_total_mb = ram_total_mb
        self.read_live = read_live and os.environ.get("SAM_SIMULATE_VRAM") != "1"
        self._reserved_vram_mb: float = 0.0
        self._resident_models: dict[str, float] = {}  # model_id -> estimated_vram_mb
        self._cached_live_vram_mb: float | None = None
        self._cached_live_vram_at: float = 0.0
        self._cached_gpu_util_pct: float | None = None
        self._cached_gpu_util_at: float = 0.0
        self._cached_gpu_apps: tuple[str, ...] = ()
        self._cached_gpu_apps_at: float = 0.0
    
    def vram_free_mb(self) -> float:
        """Best estimate of free VRAM (caches live nvidia-smi probe for 2s)."""
        used = sum(self._resident_models.values())
        simulated_free = max(0.0, self.vram_total_mb - used - 500.0)
        if self.read_live:
            now = time.monotonic()
            if self._cached_live_vram_mb is not None and (now - self._cached_live_vram_at) < 2.0:
                return min(self._cached_live_vram_mb, simulated_free)
            try:
                import subprocess
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if result.returncode == 0:
                    live_free = float(result.stdout.strip().splitlines()[0])
                    self._cached_live_vram_mb = live_free
                    self._cached_live_vram_at = now
                    # Respect the lower of live hardware reading and our simulated budget
                    return min(live_free, simulated_free)
            except Exception:
                pass
        return simulated_free
    
    def ram_free_mb(self) -> float:
        """Free system RAM (returns conservative simulated estimate when read_live=False)."""
        if not self.read_live:
            return self.ram_total_mb * 0.5
        try:
            import psutil
            return psutil.virtual_memory().available / (1024 * 1024)
        except Exception:
            return self.ram_total_mb * 0.5  # conservative estimate
    
    def can_load(self, model_id: str, estimated_vram_mb: float) -> bool:
        """Check if loading this model would fit."""
        if model_id in self._resident_models:
            return True  # already loaded
        free = self.vram_free_mb()
        return estimated_vram_mb <= free
    
    def mark_loaded(self, model_id: str, estimated_vram_mb: float) -> None:
        self._resident_models[model_id] = estimated_vram_mb
    
    def mark_unloaded(self, model_id: str) -> None:
        self._resident_models.pop(model_id, None)
    
    def gpu_utilization_pct(self) -> float | None:
        """Return cached GPU utilization percentage (0-100) or None if unavailable."""
        if not self.read_live:
            return None
        now = time.monotonic()
        if self._cached_gpu_util_pct is not None and (now - self._cached_gpu_util_at) < 2.0:
            return self._cached_gpu_util_pct
        try:
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode == 0:
                util = float(result.stdout.strip().splitlines()[0])
                self._cached_gpu_util_pct = util
                self._cached_gpu_util_at = now
                return util
        except Exception:
            pass
        return None

    def detect_gpu_intensive_apps(self) -> tuple[str, ...]:
        """Detect running GPU-intensive user apps (games, Roblox Studio, Blender), cached 3s."""
        if not self.read_live:
            return ()
        now = time.monotonic()
        if (now - self._cached_gpu_apps_at) < 3.0:
            return self._cached_gpu_apps
        found: list[str] = []
        try:
            import psutil
            for proc in psutil.process_iter(["name"]):
                n = (proc.info.get("name") or "").lower()
                if n in _GPU_INTENSIVE_APPS and n not in found:
                    found.append(n)
        except Exception:
            pass
        self._cached_gpu_apps = tuple(found)
        self._cached_gpu_apps_at = now
        return self._cached_gpu_apps

    def estimate_switch_cost_s(self, model_id: str, estimated_vram_mb: float) -> float:
        """Estimate model-swap latency in seconds (0s if already resident)."""
        if model_id in self._resident_models:
            return 0.0
        base = 12.0 if self._resident_models else 5.0
        spill_penalty = 8.0 if estimated_vram_mb > 5500.0 else 0.0
        return base + spill_penalty

    def evaluate_schedule(
        self,
        model_id: str,
        estimated_vram_mb: float,
        *,
        priority: int = 5,
        is_background: bool = False,
    ) -> ScheduleDecision:
        """Decide whether to run or defer inference using VRAM, RAM, residency, switching cost, GPU apps & priority."""
        switch_cost = self.estimate_switch_cost_s(model_id, estimated_vram_mb)
        gpu_apps = self.detect_gpu_intensive_apps()
        low_priority = is_background or priority < 5

        if low_priority:
            if os.environ.get("SAM_GPU_BUSY") == "1" or gpu_apps:
                return ScheduleDecision(
                    allow=False,
                    defer_reason=f"GPU busy with user workload ({', '.join(gpu_apps) or 'SAM_GPU_BUSY'}); deferring background inference",
                    estimated_switch_cost_s=switch_cost,
                    gpu_intensive_apps=gpu_apps,
                )
            util = self.gpu_utilization_pct()
            if util is not None and util >= 75.0 and not self._resident_models:
                return ScheduleDecision(
                    allow=False,
                    defer_reason=f"GPU utilization {util:.0f}% >= 75%; deferring background inference",
                    estimated_switch_cost_s=switch_cost,
                    gpu_intensive_apps=gpu_apps,
                )
            ram_free = self.ram_free_mb()
            if ram_free < 2048.0:
                return ScheduleDecision(
                    allow=False,
                    defer_reason=f"System RAM pressure ({ram_free:.0f}MB free < 2048MB); deferring background inference",
                    estimated_switch_cost_s=switch_cost,
                    gpu_intensive_apps=gpu_apps,
                )
            if switch_cost > 0.0 and self._resident_models and not self.can_load(model_id, estimated_vram_mb):
                return ScheduleDecision(
                    allow=False,
                    defer_reason=f"Avoiding model thrashing (switch_cost={switch_cost:.0f}s) for low-priority request",
                    estimated_switch_cost_s=switch_cost,
                    gpu_intensive_apps=gpu_apps,
                )

        return ScheduleDecision(
            allow=True,
            estimated_switch_cost_s=switch_cost,
            gpu_intensive_apps=gpu_apps,
        )

    def is_gpu_busy(self, *, threshold_util_pct: float = 75.0, min_free_vram_mb: float = 1500.0) -> bool:
        """True when external GPU load (e.g., gaming/Roblox Studio) leaves too little headroom."""
        if os.environ.get("SAM_GPU_BUSY") == "1":
            return True
        if self.detect_gpu_intensive_apps():
            return True
        util = self.gpu_utilization_pct()
        if util is not None and util >= threshold_util_pct and not self._resident_models:
            return True
        if self.read_live and self.vram_free_mb() < min_free_vram_mb and not self._resident_models:
            return True
        return False

    def status(self) -> dict[str, Any]:
        return {
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb(),
            "ram_free_mb": self.ram_free_mb(),
            "gpu_utilization_pct": self.gpu_utilization_pct(),
            "gpu_busy": self.is_gpu_busy(),
            "resident_models": dict(self._resident_models),
        }


class InferenceQueue:
    """Serializes inference requests to prevent concurrent model loads
    on a single-GPU system. Allows concurrent requests to the SAME
    model but serializes cross-model requests that would require swaps.
    """
    
    def __init__(self):
        self._lock = asyncio.Lock()
        self._active_model: str | None = None
        self._active_count: int = 0
        self._model_lock = asyncio.Lock()
    
    async def acquire(self, model_id: str, timeout: float = 30.0) -> None:
        """Acquire permission to run inference on model_id without deadlocking."""
        deadline = time.monotonic() + timeout
        while True:
            async with self._model_lock:
                if self._active_model == model_id or self._active_count == 0:
                    self._active_model = model_id
                    self._active_count += 1
                    return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {timeout:g}s waiting for the inference queue (model={model_id})"
                )
            await asyncio.sleep(0.05)
    
    async def release(self, model_id: str) -> None:
        """Release inference permission."""
        async with self._model_lock:
            self._active_count = max(0, self._active_count - 1)
            if self._active_count == 0:
                self._active_model = None


class UnifiedModelGateway:
    """SAM's single authority for all local model inference.
    
    Usage:
        gateway = UnifiedModelGateway()
        await gateway.initialize()
        
        # High-level API (preferred)
        result = await gateway.generate(InferenceRequest(
            system_prompt="You are SAM.",
            messages=[{"role": "user", "content": "Hello"}],
            role=InferenceRole.CHAT,
        ))
        
        # Legacy compatibility — returns plain string like old LLMCaller
        chat_caller = gateway.as_chat_caller()
        text = await chat_caller("system prompt", [{"role": "user", "content": "hi"}])
        
        tool_caller = gateway.as_tool_caller()
        # Same signature as agent_system/llm_bridge_v2.py callers
    """
    
    def __init__(
        self,
        ollama_host: str | None = None,
        default_model: str | None = None,
        coding_model: str | None = None,
        fallback_model: str | None = None,
        resource_budget: ResourceBudget | None = None,
        # Legacy gateway for backward compatibility during migration
        legacy_gateway: Any | None = None,
    ):
        self._ollama_host = (ollama_host or _OLLAMA_HOST).rstrip("/")
        if self._ollama_host.endswith("/v1"):
            self._ollama_host = self._ollama_host[:-3]
        
        self._default_model = default_model or _DEFAULT_MODEL
        self._coding_model = coding_model or _CODING_MODEL
        self._fallback_model = fallback_model or _FALLBACK_MODEL
        
        self._budget = resource_budget or ResourceBudget()
        self._queue = InferenceQueue()
        self._slots: dict[str, ModelSlot] = {}
        self._initialized = False
        self._legacy_gateway = legacy_gateway
        
        # Telemetry
        self._total_requests = 0
        self._total_errors = 0
        self._total_tokens = 0
        
        # Active model tracking for VRAM management
        self._current_resident_model: str | None = None

        # Resident LoRA adapter daemon process management
        self._adapter_daemon_proc: Any | None = None
        self._adapter_daemon_adapter: str | None = None
        self._adapter_daemon_lock: asyncio.Lock | None = None
    
    @staticmethod
    def _estimate_vram(name: str) -> float:
        low = (name or "").lower()
        if "14b" in low or "16b" in low or "coder-v2" in low:
            return 8900.0
        if "7b" in low or "8b" in low:
            return 4700.0
        return 1900.0

    def _register_ollama_slots(self, installed: list[str]) -> None:
        """Register available Ollama model slots from a discovered model list."""
        model_configs = [
            (self._default_model, {InferenceRole.CHAT, InferenceRole.PLANNING, InferenceRole.ANALYSIS}, self._estimate_vram(self._default_model), 10),
            (self._coding_model, {InferenceRole.CODING}, self._estimate_vram(self._coding_model), 5),
            (self._fallback_model, {InferenceRole.CHAT, InferenceRole.PLANNING}, self._estimate_vram(self._fallback_model), 1),
        ]
        if self._default_model != "qwen2.5:7b" and self._fallback_model != "qwen2.5:7b":
            model_configs.append(
                ("qwen2.5:7b", {InferenceRole.CHAT, InferenceRole.PLANNING, InferenceRole.ANALYSIS}, 4700.0, 2)
            )

        for model_name, roles, vram_est, priority in model_configs:
            slot_id = f"ollama:{model_name}"
            if slot_id in self._slots:
                existing = self._slots[slot_id]
                existing.roles = frozenset(existing.roles | roles)
                existing.priority = max(existing.priority, priority)
                continue
            clean_name = model_name.split(":")[0] if ":" in model_name else model_name
            has_tag = ":" in model_name
            matched = (model_name in installed) or (
                not has_tag and any(inst.split(":")[0] == clean_name for inst in installed)
            )
            if matched:
                slot = ModelSlot(
                    model_id=slot_id,
                    ollama_name=model_name,
                    roles=frozenset(roles),
                    estimated_vram_mb=vram_est,
                    priority=priority,
                )
                self._slots[slot.model_id] = slot
                _log.info(
                    "Registered model slot: %s (roles=%s, vram=%dMB, priority=%d)",
                    slot.model_id, [r.value for r in roles], vram_est, priority,
                )

        default_slot = self._slots.get(f"ollama:{self._default_model}")
        if default_slot:
            default_slot.roles = frozenset(
                default_slot.roles | {InferenceRole.TOOL}
            )

    async def initialize(self) -> None:
        """Discover installed models and register default slots."""
        if self._initialized:
            return

        _log.info("Initializing UnifiedModelGateway (host=%s)", self._ollama_host)

        # Discover installed Ollama models
        installed = await self._discover_ollama_models()
        _log.info("Ollama models discovered: %s", installed)
        self._register_ollama_slots(installed)

        # Register Local Fine-Tuned SAM LoRA Adapters (Isolated Evaluation Role by default)
        from pathlib import Path
        # Isolated by default ("0"): luna_7b_agent_v2 is reserved for controlled
        # testing, evaluation, and benchmarking (InferenceRole.EVALUATION or
        # explicit preferred_model). Set SAM_USE_FINETUNED_ADAPTER=1 to opt in
        # to using it as the primary chat/tool model.
        adapter_enabled = os.environ.get("SAM_USE_FINETUNED_ADAPTER", "0") == "1"
        active_adapter_name = os.environ.get("SAM_ADAPTER_NAME", "luna_7b_agent_v2")
        known_adapters = ["luna_7b_agent_v2", "luna_7b_agent", "sam_qlora_7b", "sam_qlora_pilot"]
        for ad_name in known_adapters:
            ad_path = Path(f"experiments/language_model_finetuning/adapters/{ad_name}")
            if not ad_path.exists():
                ad_path = Path(f"adapters/{ad_name}")
            if ad_path.exists():
                is_preferred = (ad_name == active_adapter_name) or (adapter_enabled and ad_name == "luna_7b_agent_v2")
                if adapter_enabled and is_preferred:
                    prio = 100
                    roles = frozenset({
                        InferenceRole.EVALUATION,
                        InferenceRole.TOOL,
                        InferenceRole.PLANNING,
                        InferenceRole.CHAT,
                        InferenceRole.ANALYSIS,
                    })
                else:
                    prio = 0
                    roles = frozenset({InferenceRole.EVALUATION})
                adapter_slot = ModelSlot(
                    model_id=f"sam_adapter:{ad_name}",
                    ollama_name=f"sam_adapter:{ad_name}",
                    roles=roles,
                    estimated_vram_mb=4200.0 if "7b" in ad_name else 3200.0,
                    priority=prio,
                )
                self._slots[adapter_slot.model_id] = adapter_slot
                _log.info(
                    "Registered fine-tuned adapter slot: %s (priority=%d, roles=%s, vram=%.0fMB)",
                    adapter_slot.model_id, adapter_slot.priority, [r.value for r in roles], adapter_slot.estimated_vram_mb,
                )
        
        self._initialized = True
        _log.info(
            "UnifiedModelGateway initialized: %d models registered", len(self._slots)
        )
    
    async def _discover_ollama_models(self) -> list[str]:
        """Query Ollama for installed models."""
        import urllib.request
        import urllib.error
        
        url = f"{self._ollama_host}/api/tags"
        try:
            def _fetch():
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            
            data = await asyncio.get_event_loop().run_in_executor(None, _fetch)
            return [m["name"] for m in data.get("models", [])]
        except Exception as exc:
            _log.warning("Could not discover Ollama models: %s", exc)
            return []
    
    def _select_model(self, request: InferenceRequest) -> ModelSlot | None:
        """Select the best model for a request based on role and availability."""
        # Explicit model preference
        if request.preferred_model:
            for slot in self._slots.values():
                if (slot.ollama_name == request.preferred_model or
                    slot.model_id == request.preferred_model):
                    return slot
        
        # Role-based selection: find highest priority model that serves this role
        candidates = [
            s for s in self._slots.values()
            if request.role in s.roles
        ]
        if not candidates:
            # Fallback: any model that can do CHAT
            candidates = [
                s for s in self._slots.values()
                if InferenceRole.CHAT in s.roles
            ]
        
        if not candidates:
            return None
        
        # Sort by priority (highest first), then by whether already resident
        candidates.sort(key=lambda s: (s.is_resident, s.priority), reverse=True)
        return candidates[0]
    
    async def _ensure_model_loaded(self, slot: ModelSlot) -> None:
        """Ensure the model is loaded in Ollama, managing VRAM budget.
        
        On a 6GB VRAM card, only one large model fits. If a different
        model is currently resident, we must unload it first.
        """
        if slot.is_resident:
            return
        
        # Check if we need to evict the current model
        if (self._current_resident_model and 
            self._current_resident_model != slot.model_id):
            current_slot = self._slots.get(self._current_resident_model)
            if current_slot:
                await self._unload_model(current_slot)
        
        # Check VRAM budget
        if not self._budget.can_load(slot.model_id, slot.estimated_vram_mb):
            # Try to evict other models
            for other in self._slots.values():
                if other.model_id != slot.model_id and other.is_resident:
                    await self._unload_model(other)
                    if self._budget.can_load(slot.model_id, slot.estimated_vram_mb):
                        break
        
        # Ollama auto-loads on first request, so we just track state
        slot.is_resident = True
        self._current_resident_model = slot.model_id
        self._budget.mark_loaded(slot.model_id, slot.estimated_vram_mb)
        _log.info("Model %s marked as resident (VRAM ~%dMB)", slot.ollama_name, slot.estimated_vram_mb)
    
    async def _unload_model(self, slot: ModelSlot) -> None:
        """Explicitly unload a model from Ollama to free VRAM."""
        import urllib.request
        import urllib.error
        
        _log.info("Unloading model %s to free VRAM", slot.ollama_name)
        
        url = f"{self._ollama_host}/api/chat"
        payload = json.dumps({
            "model": slot.ollama_name,
            "messages": [],
            "stream": False,
            "keep_alive": 0,  # Immediate unload
        }).encode("utf-8")
        
        def _post():
            req = urllib.request.Request(
                url, data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    resp.read()
            except Exception as exc:
                _log.debug("Unload request for %s: %s", slot.ollama_name, exc)
        
        try:
            await asyncio.get_event_loop().run_in_executor(None, _post)
        except Exception:
            pass
        
        slot.is_resident = False
        self._budget.mark_unloaded(slot.model_id)
        if self._current_resident_model == slot.model_id:
            self._current_resident_model = None
    
    async def generate(self, request: InferenceRequest) -> InferenceResult:
        """The ONE entry point for all inference in SAM.
        
        Routes to the appropriate model, manages resources, handles
        timeouts and fallbacks.
        """
        if not self._initialized:
            await self.initialize()
        
        t0 = time.monotonic()
        self._total_requests += 1
        correlation_id = request.correlation_id or uuid.uuid4().hex[:12]

        is_bg = bool(request.options.get("background"))
        if is_bg and self._budget.is_gpu_busy():
            _log.info("Deferring background inference [%s]: GPU busy with user workload", correlation_id)
            return InferenceResult(
                status=InferenceStatus.VRAM_EXCEEDED,
                error="GPU busy with user workload; deferring background inference",
                role=request.role,
            )

        # Select model (lazy re-probe Ollama if no installed slot was found at boot)
        slot = self._select_model(request)
        if slot is None:
            installed = await self._discover_ollama_models()
            if installed:
                self._register_ollama_slots(installed)
                slot = self._select_model(request)
        if slot is None:
            _log.error("No model available for role=%s", request.role.value)
            return InferenceResult(
                status=InferenceStatus.MODEL_UNAVAILABLE,
                error=f"No model registered for role {request.role.value}",
                role=request.role,
            )

        # Multi-factor scheduling check (VRAM, RAM, residency, switch cost, GPU apps, priority)
        is_bg = bool(request.options.get("background"))
        req_prio = int(request.options.get("priority", 2 if is_bg else 7))
        sched = self._budget.evaluate_schedule(
            slot.model_id,
            slot.estimated_vram_mb,
            priority=req_prio,
            is_background=is_bg,
        )
        if not sched.allow:
            _log.info("Deferring inference [%s]: %s", correlation_id, sched.defer_reason)
            return InferenceResult(
                status=InferenceStatus.VRAM_EXCEEDED,
                error=sched.defer_reason,
                role=request.role,
            )
        
        _log.debug(
            "Inference [%s] role=%s model=%s caller=%s",
            correlation_id, request.role.value, slot.ollama_name, request.caller,
        )
        
        # Acquire queue slot (serializes cross-model swaps)
        await self._queue.acquire(slot.model_id)
        acquired = True
        try:
            # Ensure model is loaded
            await self._ensure_model_loaded(slot)
            
            # Build and execute the inference call
            if slot.model_id.startswith("sam_adapter:"):
                result = await asyncio.wait_for(
                    self._call_adapter(slot, request),
                    timeout=request.timeout_seconds,
                )
            else:
                result = await asyncio.wait_for(
                    self._call_ollama(slot, request),
                    timeout=request.timeout_seconds,
                )
            
            duration = time.monotonic() - t0
            slot.call_count += 1
            slot.last_used = time.monotonic()
            
            result.model_id = slot.ollama_name
            result.role = request.role
            result.duration_seconds = duration
            result = self._validate_inference_result(request, result)
            
            _log.info(
                "Inference [%s] completed: model=%s role=%s status=%s duration=%.1fs",
                correlation_id, slot.ollama_name, request.role.value, result.status.value, duration,
            )
            return result
            
        except asyncio.TimeoutError:
            duration = time.monotonic() - t0
            self._total_errors += 1
            slot.errors += 1
            _log.warning(
                "Inference [%s] timed out after %.1fs (model=%s)",
                correlation_id, duration, slot.ollama_name,
            )
            
            # Try capability-compatible fallback model
            fallback = self._get_fallback(slot, role=request.role)
            if fallback:
                _log.info("Attempting fallback to %s", fallback.ollama_name)
                try:
                    result = await self._dispatch(fallback, request)
                    active_id = fallback.model_id if fallback.model_id.startswith("ollama:") else f"ollama:{fallback.ollama_name}"
                    result.model_id = active_id
                    result.role = request.role
                    result.duration_seconds = time.monotonic() - t0
                    result.fallback_from = slot.model_id
                    result.metadata["fallback_from"] = slot.model_id
                    return result
                except Exception:
                    pass
            
            return InferenceResult(
                status=InferenceStatus.TIMEOUT,
                error=f"Inference timed out after {duration:.1f}s",
                model_id=slot.ollama_name,
                role=request.role,
                duration_seconds=duration,
            )
            
        except Exception as exc:
            duration = time.monotonic() - t0
            self._total_errors += 1
            slot.errors += 1
            _log.error(
                "Inference [%s] failed: %s (model=%s)",
                correlation_id, exc, slot.ollama_name,
            )
            # Automatic capability-compatible fallback to lighter/available model
            fallback_slot = self._get_fallback(slot, role=request.role)
            if fallback_slot is not None and fallback_slot.model_id != slot.model_id:
                _log.warning(
                    "Attempting automatic fallback from %s to %s",
                    slot.model_id, fallback_slot.model_id
                )
                try:
                    fallback_result = await self._dispatch(fallback_slot, request)
                    active_id = fallback_slot.model_id if fallback_slot.model_id.startswith("ollama:") else f"ollama:{fallback_slot.ollama_name}"
                    fallback_result.model_id = active_id
                    fallback_result.fallback_from = slot.model_id
                    fallback_result.metadata["fallback_from"] = slot.model_id
                    return fallback_result
                except Exception as fb_exc:
                    _log.error("Fallback inference to %s also failed: %s", fallback_slot.model_id, fb_exc)

            return InferenceResult(
                status=InferenceStatus.ERROR,
                error=str(exc),
                model_id=slot.ollama_name,
                role=request.role,
                duration_seconds=duration,
            )
        finally:
            if acquired:
                await self._queue.release(slot.model_id)

    async def _dispatch(self, slot: ModelSlot, request: InferenceRequest) -> InferenceResult:
        """Dispatch inference to either adapter or ollama backend based on slot."""
        if slot.model_id.startswith("sam_adapter:"):
            return await asyncio.wait_for(
                self._call_adapter(slot, request),
                timeout=request.timeout_seconds,
            )
        else:
            return await asyncio.wait_for(
                self._call_ollama(slot, request),
                timeout=request.timeout_seconds,
            )
    
    async def _call_ollama(self, slot: ModelSlot, request: InferenceRequest) -> InferenceResult:
        """Execute inference against Ollama's /api/chat endpoint."""
        import urllib.request
        import urllib.error
        
        url = f"{self._ollama_host}/api/chat"
        
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.extend(request.messages)
        
        # Build Ollama payload
        options = {
            "num_ctx": int(os.environ.get("SAM_NUM_CTX", "2560")),
            "temperature": request.temperature if request.temperature is not None else float(os.environ.get("SAM_LLM_TEMPERATURE", "0.1")),
            "top_p": 0.9,
            "top_k": 20,
            "seed": 7,
        }
        if request.max_tokens:
            options["num_predict"] = request.max_tokens
        else:
            options["num_predict"] = int(os.environ.get("SAM_LLM_MAX_TOKENS", "2048"))
        
        # Merge caller-provided options
        options.update(request.options)
        
        payload: dict[str, Any] = {
            "model": slot.ollama_name,
            "messages": messages,
            "stream": False,
            "keep_alive": "24h",
            "options": options,
        }
        
        if request.json_mode:
            payload["format"] = "json"
        
        payload_bytes = json.dumps(payload).encode("utf-8")
        
        def _post() -> dict:
            req = urllib.request.Request(
                url, data=payload_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=request.timeout_seconds) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                    err_detail = json.loads(err_body).get("error", err_body)
                except Exception:
                    err_detail = str(exc)
                raise ConnectionError(
                    f"Ollama rejected request (HTTP {exc.code}, model={slot.ollama_name}): {err_detail}"
                ) from exc
            except urllib.error.URLError as exc:
                raise ConnectionError(
                    f"Could not reach Ollama at {self._ollama_host}: {exc}"
                ) from exc
        
        body = await asyncio.get_event_loop().run_in_executor(None, _post)
        
        content = (body.get("message") or {}).get("content", "")
        
        # Parse token counts from Ollama response
        tokens_in = body.get("prompt_eval_count")
        tokens_out = body.get("eval_count")
        
        return InferenceResult(
            status=InferenceStatus.SUCCESS,
            text=content,
            model_id=slot.ollama_name,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            raw=body,
        )

    async def _evict_ollama_vram(self) -> None:
        """Signal Ollama to unload models from VRAM (keep_alive: 0) to ensure exclusive VRAM for GPU workers."""
        import urllib.request
        models_to_evict = {
            self._default_model,
            self._coding_model,
            self._fallback_model,
            "qwen2.5:7b",
            "qwen2.5:3b-instruct",
            "qwen2.5:3b",
            "deepseek-coder-v2:latest",
        }
        for model in sorted(m for m in models_to_evict if m):
            try:
                url = f"{self._ollama_host}/api/generate"
                payload = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                def _evict():
                    try:
                        with urllib.request.urlopen(req, timeout=1.5):
                            pass
                    except Exception:
                        pass
                await asyncio.get_event_loop().run_in_executor(None, _evict)
            except Exception:
                pass

    def _stop_adapter_daemon(self) -> None:
        """Stop resident adapter daemon if running and release GPU VRAM."""
        if self._adapter_daemon_proc is not None:
            proc = self._adapter_daemon_proc
            self._adapter_daemon_proc = None
            self._adapter_daemon_adapter = None
            try:
                if proc.poll() is None and proc.stdin:
                    proc.stdin.write(json.dumps({"action": "shutdown"}) + "\n")
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.terminate()
            except Exception:
                pass
            _log.info("Luna 7B resident daemon stopped")

    async def _ensure_adapter_daemon(self, adapter_dir: Path) -> Any:
        """Ensure persistent resident adapter daemon is running and responsive."""
        if self._adapter_daemon_lock is None:
            self._adapter_daemon_lock = asyncio.Lock()

        async with self._adapter_daemon_lock:
            if self._adapter_daemon_proc is not None:
                if self._adapter_daemon_proc.poll() is None and self._adapter_daemon_adapter == str(adapter_dir):
                    return self._adapter_daemon_proc
                self._stop_adapter_daemon()

            # Evict Ollama before launching Luna 7B
            await self._evict_ollama_vram()

            import subprocess
            venv_py = Path("experiments/language_model_finetuning/.venv/Scripts/python.exe")
            infer_script = Path("experiments/language_model_finetuning/scripts/adapter_infer.py")
            cmd = [
                str(venv_py),
                str(infer_script),
                "--server",
                "--adapter",
                str(adapter_dir),
            ]
            _log.info("Spawning resident Luna 7B daemon: %s", cmd)
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            loop = asyncio.get_event_loop()
            try:
                deadline = time.monotonic() + 240.0
                ready_resp = {}
                while time.monotonic() < deadline:
                    rem = max(1.0, deadline - time.monotonic())
                    line = await asyncio.wait_for(
                        loop.run_in_executor(None, proc.stdout.readline),
                        timeout=rem,
                    )
                    if not line:
                        raise RuntimeError(f"Daemon exited prematurely (code={proc.poll()})")
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        ready_resp = json.loads(stripped)
                        break
                    except json.JSONDecodeError:
                        _log.debug("Ignoring non-JSON daemon startup line: %s", stripped[:120])
                        continue
                if ready_resp.get("status") != "ready":
                    proc.terminate()
                    raise RuntimeError(f"Daemon readiness failure: {ready_resp}")
            except asyncio.TimeoutError:
                if proc.poll() is None:
                    proc.terminate()
                raise RuntimeError("Failed to start Luna resident daemon: timed out after 240s")
            except Exception as exc:
                if proc.poll() is None:
                    proc.terminate()
                raise RuntimeError(f"Failed to start Luna resident daemon: {exc}")

            self._adapter_daemon_proc = proc
            self._adapter_daemon_adapter = str(adapter_dir)
            _log.info("Luna 7B resident daemon initialized successfully (PID %d)", proc.pid)
            return proc

    async def _call_adapter(self, slot: ModelSlot, request: InferenceRequest) -> InferenceResult:
        """Execute inference against the local fine-tuned LoRA adapter (Phase 3.1 / Phase 3.2 / Phase 3.3)."""
        import subprocess
        from pathlib import Path

        venv_py = Path("experiments/language_model_finetuning/.venv/Scripts/python.exe")
        infer_script = Path("experiments/language_model_finetuning/scripts/adapter_infer.py")
        ad_name = slot.model_id.split(":", 1)[1] if ":" in slot.model_id else "luna_7b_agent_v2"
        adapter_dir = Path(f"experiments/language_model_finetuning/adapters/{ad_name}")
        if not adapter_dir.exists():
            adapter_dir = Path(f"adapters/{ad_name}")
        if not adapter_dir.exists():
            adapter_dir = Path("experiments/language_model_finetuning/adapters/luna_7b_agent_v2")
        if not adapter_dir.exists():
            adapter_dir = Path("experiments/language_model_finetuning/adapters/sam_qlora_7b")

        # Attempt resident daemon path first (fast, multi-turn aware)
        try:
            proc = await self._ensure_adapter_daemon(adapter_dir)
            loop = asyncio.get_event_loop()
            req_payload = {
                "system": request.system_prompt or "You are SAM, a focused AI assistant running locally.",
                "prompt": request.messages[-1].get("content", "") if request.messages else "",
                "messages": request.messages,
                "temperature": request.temperature or 0.0,
                "max_tokens": request.max_tokens or 512,
            }

            def _exchange() -> dict:
                proc.stdin.write(json.dumps(req_payload) + "\n")
                proc.stdin.flush()
                out_line = proc.stdout.readline()
                if not out_line:
                    raise RuntimeError("Luna resident daemon output stream closed")
                return json.loads(out_line.strip())

            resp = await asyncio.wait_for(
                loop.run_in_executor(None, _exchange),
                timeout=request.timeout_seconds
            )
            if resp.get("status") == "success":
                clean_text = resp.get("text", "").strip()
                tokens_out = len(clean_text.split())
                return InferenceResult(
                    status=InferenceStatus.SUCCESS,
                    text=clean_text,
                    model_id=slot.model_id,
                    role=request.role,
                    tokens_out=tokens_out,
                    duration_seconds=(resp.get("latency_ms", 0.0) / 1000.0),
                )
            else:
                _log.warning("Resident daemon returned error (%s); trying one-shot fallback", resp.get("error"))
        except Exception as daemon_err:
            _log.warning("Resident daemon execution failed (%s); trying one-shot subprocess", daemon_err)
            self._stop_adapter_daemon()

        # One-shot fallback execution if resident daemon fails
        user_prompt = ""
        for m in request.messages:
            if m.get("role") == "user":
                user_prompt = m.get("content", "")

        def _run() -> str:
            cmd = [
                str(venv_py), str(infer_script),
                "--adapter", str(adapter_dir),
                "--system", request.system_prompt or "You are SAM, a focused AI assistant running locally.",
                "--prompt", user_prompt,
            ]
            res = subprocess.run(
                cmd, capture_output=True, text=True, timeout=request.timeout_seconds,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if res.returncode != 0:
                raise RuntimeError(f"Adapter inference error (code {res.returncode}): {res.stderr}")
            return res.stdout

        raw_output = await asyncio.get_event_loop().run_in_executor(None, _run)
        clean_text = raw_output.strip()
        if "]:" in clean_text:
            clean_text = clean_text.split("]:", 1)[1].strip()

        return InferenceResult(
            status=InferenceStatus.SUCCESS,
            text=clean_text,
            model_id=slot.model_id,
            role=request.role,
        )
    
    def _validate_inference_result(self, request: InferenceRequest, result: InferenceResult) -> InferenceResult:
        """Validate model output against empty responses, malformed JSON, and runaway length."""
        if result.status != InferenceStatus.SUCCESS:
            return result
        text = result.text or ""
        if not text.strip() and not result.tool_calls:
            result.status = InferenceStatus.ERROR
            result.error = "Model returned empty response"
            return result

        max_output_chars = int(request.options.get("max_output_chars", 65536))
        if len(text) > max_output_chars:
            result.text = text[:max_output_chars]
            result.metadata["truncated_output"] = True

        if request.json_mode and text.strip():
            candidate = text.strip()
            if candidate.startswith("```"):
                lines = candidate.splitlines()
                if len(lines) >= 3 and lines[-1].strip().startswith("```"):
                    candidate = "\n".join(lines[1:-1]).strip()
            try:
                json.loads(candidate)
            except Exception as exc:
                result.status = InferenceStatus.ERROR
                result.error = f"Model returned malformed JSON in json_mode: {exc}"
        return result

    def _get_fallback(self, failed_slot: ModelSlot, role: InferenceRole | None = None) -> ModelSlot | None:
        """Find the lightest available, capability-compatible Ollama fallback model."""
        base = [
            slot for slot in self._slots.values()
            if slot.model_id != failed_slot.model_id
            and not slot.model_id.startswith("sam_adapter:")
            and getattr(slot, "installed", True)
            and slot.estimated_vram_mb < failed_slot.estimated_vram_mb
        ]
        candidates = [slot for slot in base if role is None or role in slot.roles]
        if not candidates and role is not None:
            # No exact role match: fall back to any lighter chat/planning model.
            candidates = [
                slot for slot in base
                if any(r in slot.roles for r in (InferenceRole.CHAT, InferenceRole.PLANNING))
            ]
        if not candidates:
            return None
        candidates.sort(key=lambda s: s.estimated_vram_mb)
        return candidates[0]
    
    # ---- Legacy compatibility adapters ----
    
    def as_chat_caller(self) -> LLMCaller:
        """Returns a callable with the brain/llm_bridge.py signature:
            async fn(system: str, messages: list[dict]) -> str
        
        This is the bridge that lets Brain, Executive, and Planner
        use the gateway without any interface changes.
        """
        gateway = self
        
        async def _chat_caller(system: str, messages: list[dict]) -> str:
            result = await gateway.generate(InferenceRequest(
                system_prompt=system,
                messages=messages,
                role=InferenceRole.CHAT,
                caller="brain.chat",
            ))
            if result.status != InferenceStatus.SUCCESS:
                raise ConnectionError(result.error or f"Inference failed: {result.status.value}")
            return result.text or ""
        
        return _chat_caller
    
    def as_coding_caller(self) -> LLMCaller:
        """Returns a caller that routes to the coding specialist."""
        gateway = self
        
        async def _coding_caller(system: str, messages: list[dict]) -> str:
            result = await gateway.generate(InferenceRequest(
                system_prompt=system,
                messages=messages,
                role=InferenceRole.CODING,
                caller="coding.specialist",
            ))
            if result.status != InferenceStatus.SUCCESS:
                raise ConnectionError(result.error or f"Coding inference failed: {result.status.value}")
            return result.text or ""
        
        return _coding_caller
    
    def as_tool_caller(self) -> LLMCaller:
        """Returns a caller for agent_system tool-aware inference.
        
        This wraps the gateway's generate() to match the signature
        agent_system expects: async fn(system, messages) -> str
        with JSON mode enabled for structured tool call output.
        """
        gateway = self
        
        async def _tool_caller(system: str, messages: list[dict]) -> str:
            result = await gateway.generate(InferenceRequest(
                system_prompt=system,
                messages=messages,
                role=InferenceRole.TOOL,
                json_mode=True,
                caller="agent_system.tool",
            ))
            if result.status != InferenceStatus.SUCCESS:
                raise ConnectionError(result.error or f"Tool inference failed: {result.status.value}")
            return result.text or ""
        
        return _tool_caller
    
    def as_planning_caller(self) -> LLMCaller:
        """Returns a caller for planning/reasoning tasks."""
        gateway = self
        
        async def _planning_caller(system: str, messages: list[dict]) -> str:
            result = await gateway.generate(InferenceRequest(
                system_prompt=system,
                messages=messages,
                role=InferenceRole.PLANNING,
                json_mode=True,
                caller="cognition.planning",
            ))
            if result.status != InferenceStatus.SUCCESS:
                raise ConnectionError(result.error or f"Planning inference failed: {result.status.value}")
            return result.text or ""
        
        return _planning_caller
    
    # ---- Hot-swap support (preserves LLMRouter interface) ----
    
    def set_active(self, backend: str, **kwargs) -> None:
        """Hot-swap the default chat model. Preserves the LLMRouter.set_active() interface."""
        model = kwargs.get("model", self._default_model)
        self._default_model = model
        # Update the default slot's ollama_name
        for slot in self._slots.values():
            if InferenceRole.CHAT in slot.roles and slot.priority >= 5:
                slot.ollama_name = model
                slot.is_resident = False  # Will reload on next call
                _log.info("Hot-swapped chat model to %s", model)
                break
    
    def set_coding_model(self, model: str | None) -> None:
        """Hot-swap the coding specialist model."""
        if model is None:
            return
        self._coding_model = model
        for slot in self._slots.values():
            if InferenceRole.CODING in slot.roles:
                slot.ollama_name = model
                slot.is_resident = False
                _log.info("Hot-swapped coding model to %s", model)
                break
    
    @property
    def current_backend(self) -> str:
        return "ollama"
    
    @property
    def current_kwargs(self) -> dict:
        return {"model": self._default_model, "base_url": f"{self._ollama_host}/v1"}
    
    def describe(self) -> dict:
        return {"backend": "ollama", "model": self._default_model}

    async def list_models(self) -> list[dict[str, Any]]:
        """Return installed/registered local models formatted for UI model management."""
        installed = set(await self._discover_ollama_models())
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for slot in self._slots.values():
            mid = slot.ollama_name or slot.model_id
            seen.add(mid)
            size_gb = round(float(slot.estimated_vram_mb or 0.0) / 1024.0, 2)
            rows.append({
                "id": mid,
                "name": mid,
                "backend": getattr(slot, "provider", "ollama"),
                "roles": [r.value for r in slot.roles],
                "installed": mid in installed or getattr(slot, "provider", "ollama") != "ollama",
                "active": mid == self._default_model,
                "is_resident": slot.is_resident,
                "size_gb": size_gb,
                "exceeds_vram": size_gb > 6.0,
                "vram_note": f"{size_gb:.1f} GB > 6 GB VRAM (RAM spillover)" if size_gb > 6.0 else "",
            })
        for name in sorted(installed):
            if name not in seen:
                est_gb = round(self._estimate_vram(name) / 1024.0, 2)
                rows.append({
                    "id": name,
                    "name": name,
                    "backend": "ollama",
                    "roles": ["chat"],
                    "installed": True,
                    "active": name == self._default_model,
                    "is_resident": False,
                    "size_gb": est_gb,
                    "exceeds_vram": est_gb > 6.0,
                    "vram_note": f"{est_gb:.1f} GB > 6 GB VRAM (RAM spillover)" if est_gb > 6.0 else "",
                })
        return rows

    async def switch_chat_model(self, model_id: str) -> dict[str, Any]:
        """Hot-swap the live chat model to an installed local model."""
        mid = (model_id or "").strip()
        if not mid:
            raise ValueError("model_id is required")
        installed = await self._discover_ollama_models()
        if installed and mid not in installed:
            raise ValueError(f"Model '{mid}' is not installed in local Ollama")
        self.set_active("ollama", model=mid)
        return {"model_id": mid, "backend": "ollama", "active": True}

    async def switch_coding_model(self, model_id: str) -> dict[str, Any]:
        """Hot-swap the coding specialist model to an installed local model."""
        mid = (model_id or "").strip()
        if not mid:
            raise ValueError("model_id is required")
        installed = await self._discover_ollama_models()
        if installed and mid not in installed:
            raise ValueError(f"Model '{mid}' is not installed in local Ollama")
        self.set_coding_model(mid)
        return {"model_id": mid, "backend": "ollama", "active": True}
    
    @property
    def coding_model(self) -> str | None:
        return self._coding_model
    
    async def call_coding(self, system: str, messages: list[dict]) -> str:
        """Direct coding call, matches LLMRouter.call_coding() signature."""
        return await self.as_coding_caller()(system, messages)
    
    async def generate_image(self, prompt: str, model_id: str | None = None, **params: Any) -> dict[str, Any]:
        """Generate an image via SAM's local ImageGenerationService after freeing Ollama VRAM."""
        import base64
        from services.image_generation.service import image_generation_service

        await self._evict_ollama_vram()
        engine = "sd15_lora"
        if model_id and "flux" in model_id.lower():
            engine = "flux_schnell"
        elif params.get("engine"):
            engine = str(params.pop("engine"))

        result = await image_generation_service.async_generate(
            prompt=prompt,
            engine=engine,
            width=params.get("width"),
            height=params.get("height"),
            steps=params.get("steps"),
            guidance_scale=params.get("guidance_scale"),
            seed=params.get("seed"),
            photorealism_mode=params.get("photorealism_mode", True),
        )
        img_bytes = Path(result["image_path"]).read_bytes()
        img_b64 = base64.b64encode(img_bytes).decode("ascii")
        return {
            "model_id": f"local:{result['engine']}",
            "images": [img_b64],
            "image_path": result["image_path"],
            "info": result,
        }

    # ---- Status and telemetry ----
    
    def status(self) -> dict[str, Any]:
        return {
            "initialized": self._initialized,
            "total_requests": self._total_requests,
            "total_errors": self._total_errors,
            "models": {
                mid: {
                    "ollama_name": slot.ollama_name,
                    "roles": [r.value for r in slot.roles],
                    "is_resident": slot.is_resident,
                    "call_count": slot.call_count,
                    "errors": slot.errors,
                    "estimated_vram_mb": slot.estimated_vram_mb,
                }
                for mid, slot in self._slots.items()
            },
            "resource_budget": self._budget.status(),
            "current_resident_model": self._current_resident_model,
        }
    
    async def shutdown(self) -> None:
        """Unload all models and release resources."""
        _log.info("UnifiedModelGateway shutting down")
        self._stop_adapter_daemon()
        for slot in self._slots.values():
            if slot.is_resident:
                await self._unload_model(slot)
