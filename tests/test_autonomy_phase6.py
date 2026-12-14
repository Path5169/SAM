from core.model_orchestrator.models import ResourceSnapshot, GPUInfo, GPUVendor
from agent_system.autonomy_phase6 import ResourceGovernor, ResourcePolicy, ResourceAwareModelSelector, ModelCandidate, MetacognitiveController


def snap(cpu=20, ram_total=16000, ram_available=12000, vram_total=8000, vram_free=7000, battery=None, plugged=None):
    return ResourceSnapshot(cpu_percent=cpu, ram_total_mb=ram_total, ram_available_mb=ram_available,
                            ram_used_mb=ram_total-ram_available,
                            gpus=[GPUInfo(GPUVendor.NVIDIA, "test", vram_total, vram_total-vram_free, vram_free, 20.0)] if vram_total else [],
                            battery_percent=battery, battery_plugged=plugged)


def test_governor_full_capacity():
    d = ResourceGovernor(ResourcePolicy(max_agents=4)).decide(snap(), 1)
    assert d.allowed and d.desired_parallelism == 4


def test_governor_throttles_cpu():
    d = ResourceGovernor(ResourcePolicy(max_agents=4)).decide(snap(cpu=88), 1)
    assert d.desired_parallelism == 2 and "cpu_soft" in d.constrained


def test_governor_pauses_critical_battery():
    d = ResourceGovernor().decide(snap(battery=10, plugged=False), 2)
    assert not d.allowed and d.desired_parallelism == 0


def test_model_selector_respects_vram():
    s = snap(vram_total=4000, vram_free=1000)
    choice = ResourceAwareModelSelector().choose([
        ModelCandidate("large", quality=.95, estimated_vram_mb=2000),
        ModelCandidate("small", quality=.75, estimated_vram_mb=700),
    ], s)
    assert choice.model_id == "small"


def test_metacognition_replans_after_failures():
    a = MetacognitiveController().assess(progress=.3, confidence=.7, risk=.4, resource_pressure=.2,
                                         active_agents=2, desired_agents=4, recent_failures=2)
    assert a.action == "replan"


def test_metacognition_verifies_high_risk():
    a = MetacognitiveController().assess(progress=.8, confidence=.9, risk=.9, resource_pressure=.2,
                                         active_agents=1, desired_agents=4, verification_score=.4)
    assert a.action == "verify"
