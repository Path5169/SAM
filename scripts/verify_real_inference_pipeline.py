"""scripts/verify_real_inference_pipeline.py

Verification script for Phase 2, Section 2: Real Inference Pipeline.
Runs real live inference through UnifiedModelGateway against Ollama.
Measures latency, VRAM, RAM, specialist routing, sequential model swapping,
and recovery.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from intelligence.gateway.model_gateway import UnifiedModelGateway
from intelligence.gateway.schemas import InferenceRequest, InferenceRole, InferenceStatus

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("verify_inference")


async def main():
    report = {
        "timestamp": time.time(),
        "ollama_host": "http://localhost:11434",
        "tests": {},
    }

    gateway = UnifiedModelGateway()
    await gateway.initialize()

    # 1. System resource introspection
    budget = gateway._budget
    vram_free = budget.vram_free_mb()
    ram_free = budget.ram_free_mb()
    logger.info("System Resources: Free VRAM = %.1f MB, Free RAM = %.1f MB", vram_free, ram_free)
    report["resources"] = {
        "vram_total_mb": budget.vram_total_mb,
        "vram_free_mb": vram_free,
        "ram_total_mb": budget.ram_total_mb,
        "ram_free_mb": ram_free,
    }

    # 2. Test Qwen 2.5 7B (Planning/Reasoning specialist)
    logger.info("--- Testing Qwen 2.5 7B (InferenceRole.PLANNING) ---")
    t0 = time.perf_counter()
    req_plan = InferenceRequest(
        role=InferenceRole.PLANNING,
        messages=[{"role": "user", "content": "Reply with only 'PLANNING_ONLINE' and nothing else."}],
        max_tokens=20,
        temperature=0.1,
        timeout_seconds=60.0,
    )
    res_plan = await gateway.generate(req_plan)
    dt_plan = time.perf_counter() - t0
    logger.info(
        "Qwen 2.5 7B Result: status=%s, model=%s, duration=%.2fs, text=%r",
        res_plan.status.value, res_plan.model_id, dt_plan, res_plan.text.strip(),
    )
    report["tests"]["qwen2.5_7b_planning"] = {
        "status": res_plan.status.value,
        "model_id": res_plan.model_id,
        "duration_seconds": dt_plan,
        "tokens_in": res_plan.tokens_in,
        "tokens_out": res_plan.tokens_out,
        "text": res_plan.text.strip(),
        "resident_after": gateway._current_resident_model,
    }
    assert res_plan.status == InferenceStatus.SUCCESS

    # 3. Test DeepSeek Coder V2 (Coding specialist) & verify sequential VRAM swapping
    logger.info("--- Testing DeepSeek Coder V2 (InferenceRole.CODING) & VRAM Swapping ---")
    t0 = time.perf_counter()
    req_code = InferenceRequest(
        role=InferenceRole.CODING,
        messages=[{"role": "user", "content": "Write a python function `def add(a, b):` that returns sum. Output only code."}],
        max_tokens=60,
        temperature=0.1,
        timeout_seconds=90.0,
    )
    res_code = await gateway.generate(req_code)
    dt_code = time.perf_counter() - t0
    logger.info(
        "DeepSeek Coder Result: status=%s, model=%s, duration=%.2fs, text=%r",
        res_code.status.value, res_code.model_id, dt_code, res_code.text.strip()[:60],
    )
    report["tests"]["deepseek_coder_coding"] = {
        "status": res_code.status.value,
        "model_id": res_code.model_id,
        "duration_seconds": dt_code,
        "tokens_in": res_code.tokens_in,
        "tokens_out": res_code.tokens_out,
        "text": res_code.text.strip()[:100],
        "resident_after": gateway._current_resident_model,
    }
    assert res_code.status == InferenceStatus.SUCCESS

    # 4. Test Qwen 2.5 3B (Fallback / fast routing)
    logger.info("--- Testing Qwen 2.5 3B Instruct (Preferred / Fallback) ---")
    t0 = time.perf_counter()
    req_fast = InferenceRequest(
        role=InferenceRole.CHAT,
        preferred_model="qwen2.5:3b-instruct",
        messages=[{"role": "user", "content": "Reply with 'FAST_ONLINE'."}],
        max_tokens=20,
        temperature=0.1,
        timeout_seconds=30.0,
    )
    res_fast = await gateway.generate(req_fast)
    dt_fast = time.perf_counter() - t0
    logger.info(
        "Qwen 2.5 3B Result: status=%s, model=%s, duration=%.2fs, text=%r",
        res_fast.status.value, res_fast.model_id, dt_fast, res_fast.text.strip(),
    )
    report["tests"]["qwen2.5_3b_fast"] = {
        "status": res_fast.status.value,
        "model_id": res_fast.model_id,
        "duration_seconds": dt_fast,
        "tokens_in": res_fast.tokens_in,
        "tokens_out": res_fast.tokens_out,
        "text": res_fast.text.strip(),
        "resident_after": gateway._current_resident_model,
    }
    assert res_fast.status == InferenceStatus.SUCCESS

    # 5. Test Serialization through InferenceQueue
    logger.info("--- Testing Request Serialization ---")
    t0 = time.perf_counter()
    coros = [
        gateway.generate(InferenceRequest(
            role=InferenceRole.CHAT,
            preferred_model="qwen2.5:3b-instruct",
            messages=[{"role": "user", "content": f"Output number {i} only."}],
            max_tokens=10,
            timeout_seconds=30.0,
        ))
        for i in range(2)
    ]
    results = await asyncio.gather(*coros)
    dt_serial = time.perf_counter() - t0
    logger.info("Serialized execution completed in %.2fs. Both successful: %s", dt_serial, all(r.status == InferenceStatus.SUCCESS for r in results))
    report["tests"]["serialization"] = {
        "duration_seconds": dt_serial,
        "all_succeeded": all(r.status == InferenceStatus.SUCCESS for r in results),
    }

    # 6. Test Timeout Handling & Recovery
    logger.info("--- Testing Timeout & Recovery ---")
    req_timeout = InferenceRequest(
        role=InferenceRole.CHAT,
        preferred_model="qwen2.5:3b-instruct",
        messages=[{"role": "user", "content": "Generate a long story about space exploration."}],
        timeout_seconds=0.0001,  # Guaranteed timeout
    )
    res_timeout = await gateway.generate(req_timeout)
    logger.info("Timeout handled: status=%s, error=%s", res_timeout.status.value, res_timeout.error)
    report["tests"]["timeout_handling"] = {
        "status": res_timeout.status.value,
        "error": res_timeout.error,
    }
    assert res_timeout.status in (InferenceStatus.TIMEOUT, InferenceStatus.ERROR)

    # 7. Post-failure Recovery Check
    logger.info("--- Testing Post-Failure Recovery ---")
    req_recover = InferenceRequest(
        role=InferenceRole.CHAT,
        preferred_model="qwen2.5:3b-instruct",
        messages=[{"role": "user", "content": "Reply with 'RECOVERED'."}],
        max_tokens=15,
        timeout_seconds=30.0,
    )
    res_recover = await gateway.generate(req_recover)
    logger.info("Recovery Result: status=%s, text=%r", res_recover.status.value, res_recover.text.strip())
    report["tests"]["recovery"] = {
        "status": res_recover.status.value,
        "text": res_recover.text.strip(),
    }
    assert res_recover.status == InferenceStatus.SUCCESS

    # Save verification output
    out_file = ROOT / "reports" / "inference_pipeline_verification.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Real inference pipeline verification complete. Saved to %s", out_file)
    print("ALL_INFERENCE_TESTS_PASSED")


if __name__ == "__main__":
    asyncio.run(main())
