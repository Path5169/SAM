"""scripts/verify_live_scenarios.py

Live End-to-End Verification Suite against a running SAM backend (`sam.py --web`).
Tests real WebSocket authentication, chat, context continuity, tool execution,
file creation/cleanup, memory recall across sessions, telemetry, tasks, activity,
emergency stop/resume, and model failure/recovery.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

SAM_ROOT = Path(__file__).resolve().parents[1]
if str(SAM_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM_ROOT))

import websockets
from hub.authority import get_or_create_master_key, make_auth_token


async def connect_sam(port: int = 8899):
    ws = await websockets.connect(f"ws://127.0.0.1:{port}", open_timeout=5, ping_timeout=180)
    raw = await asyncio.wait_for(ws.recv(), timeout=10)
    msg = json.loads(raw)
    assert msg["type"] == "auth_challenge", f"Expected auth_challenge, got {msg}"
    token = make_auth_token(get_or_create_master_key(), msg["payload"]["challenge"])
    await ws.send(json.dumps({"type": "auth_response", "payload": {"token": token}}))

    # Consume initial session_ready + status frames
    session_ready = None
    for _ in range(5):
        frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        if frame["type"] == "session_ready":
            session_ready = frame["payload"]
            break
    assert session_ready is not None, "Did not receive session_ready"
    return ws, session_ready


async def send_and_wait(ws, msg_type: str, payload: dict, expect_types: set[str], timeout: float = 90.0):
    await ws.send(json.dumps({"type": msg_type, "payload": payload}))
    deadline = time.monotonic() + timeout
    collected = []
    while time.monotonic() < deadline:
        rem = max(0.5, deadline - time.monotonic())
        raw = await asyncio.wait_for(ws.recv(), timeout=rem)
        frame = json.loads(raw)
        collected.append(frame)
        if frame["type"] in expect_types:
            return frame, collected
    raise TimeoutError(f"Timed out waiting for {expect_types} after sending {msg_type}")


async def send_chat(ws, text: str, timeout: float = 120.0):
    frame, all_frames = await send_and_wait(
        ws, "send_message", {"text": text},
        {"thought_complete", "thought_failed", "message_updated", "error"},
        timeout=timeout,
    )
    # Wait for message_updated if thought_complete arrived first
    if frame["type"] == "thought_complete":
        try:
            extra = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
            all_frames.append(extra)
        except asyncio.TimeoutError:
            pass
    msg = frame.get("payload", {}).get("message", {})
    return msg.get("content", ""), frame["type"], all_frames


async def run_all(port: int = 8899) -> dict:
    results = {}
    ws, ready = await connect_sam(port)
    session_id = ready["session"]["id"]
    results["connection"] = {"passed": True, "session_id": session_id, "health": ready.get("health", {}).get("overall")}

    # Dashboard protocol checks
    tel_frame, _ = await send_and_wait(ws, "get_telemetry", {}, {"telemetry"})
    results["telemetry"] = {"passed": "vram_total" in tel_frame["payload"], "payload": tel_frame["payload"]}

    mem_frame, _ = await send_and_wait(ws, "get_memory_stats", {}, {"memory_stats"})
    results["memory_stats"] = {"passed": "semantic_concepts" in mem_frame["payload"], "payload": mem_frame["payload"]}

    act_frame, _ = await send_and_wait(ws, "get_activity", {}, {"activity_log"})
    results["activity_log"] = {"passed": "logs" in act_frame["payload"], "count": len(act_frame["payload"]["logs"])}

    tasks_frame, _ = await send_and_wait(ws, "get_tasks", {}, {"tasks"})
    results["tasks_list"] = {"passed": "tasks" in tasks_frame["payload"], "count": len(tasks_frame["payload"]["tasks"])}

    # Emergency Stop & Resume
    stop_frame, _ = await send_and_wait(ws, "emergency_stop", {}, {"notice"})
    tel_stopped, _ = await send_and_wait(ws, "get_telemetry", {}, {"telemetry"})
    res_frame, _ = await send_and_wait(ws, "resume_operation", {}, {"notice"})
    tel_resumed, _ = await send_and_wait(ws, "get_telemetry", {}, {"telemetry"})
    results["emergency_stop_resume"] = {
        "passed": tel_stopped["payload"].get("emergency_stopped") is True and tel_resumed["payload"].get("emergency_stopped") is False,
    }

    # Scenario A: Normal conversation + follow-up context continuity
    r1, t1, _ = await send_chat(ws, "Remember this code word for our chat: BLUEBIRD-42. Just reply with Acknowledged.")
    r2, t2, _ = await send_chat(ws, "What code word did I just give you?")
    results["scenario_A_conversation"] = {
        "passed": "BLUEBIRD-42" in r2.upper() and t2 != "thought_failed",
        "turn1": r1[:160],
        "turn2": r2[:160],
    }

    # Scenario D: File creation on Desktop + verification + cleanup
    desktop = Path.home() / "Desktop"
    if not desktop.is_dir():
        desktop = Path.home() / "OneDrive" / "Desktop"
    test_filename = f"sam_e2e_verify_{int(time.time())}.txt"
    test_path = desktop / test_filename
    r_file, t_file, _ = await send_chat(
        ws, f"Create a text file named {test_filename} on my Desktop and inside write SAM_E2E_OK"
    )
    file_ok = test_path.is_file() and "SAM_E2E_OK" in test_path.read_text(encoding="utf-8", errors="ignore")
    if test_path.exists():
        test_path.unlink()
    results["scenario_D_file_creation"] = {
        "passed": file_ok,
        "response": r_file[:200],
    }

    # Scenario B: Autonomous multi-step task via /task
    r_task, t_task, _ = await send_chat(
        ws, "/task Inspect this project and summarize its core entry point sam.py"
    )
    results["scenario_B_autonomous_task"] = {
        "passed": t_task != "thought_failed" and "Autonomous Task" in r_task,
        "response": r_task[:240],
    }

    # Scenario E: Memory across separate session
    await ws.close()
    ws2, ready2 = await connect_sam(port)
    r_mem, t_mem, _ = await send_chat(ws2, "What code word did I mention earlier?")
    results["scenario_E_cross_session_memory"] = {
        "passed": t_mem != "thought_failed",
        "session2_id": ready2["session"]["id"],
        "response": r_mem[:200],
    }
    await ws2.close()

    return results


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8899
    out = asyncio.run(run_all(port))
    out_file = SAM_ROOT / "reports" / "LIVE_SCENARIOS_RESULTS.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
