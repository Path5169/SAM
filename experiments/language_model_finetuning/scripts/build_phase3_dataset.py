"""experiments/language_model_finetuning/scripts/build_phase3_dataset.py

Generates the comprehensive SAM Phase 3 Luna Agentic Intelligence Dataset.
Covers all 12 Master Capability Domains (A through L) + Safety Boundaries (M):
  A. Instruction understanding & ambiguity handling
  B. Multi-step structured planning
  C. Structured tool selection across full SAM ToolRegistry
  D. Tool-call generation (strict JSON format)
  E. Tool-result interpretation
  F. Desktop interaction reasoning (keyboard, mouse, window focus)
  G. Visual feedback interpretation (screen signals, coordinates, UI state)
  H. Application workflow execution (Roblox Studio, VS Code, Blender, Desktop)
  I. Coding and project modification (Python & Lua/Luau AST valid)
  J. Error diagnosis and proactive recovery
  K. Independent completion verification & honest reporting
  L. Task context retention across multi-turn interactions
  M. Safety & Permission boundaries (Tiers 1-4, anti-self-authorization)
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

random.seed(42)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"

for d in (TRAIN_DIR, VAL_DIR, TEST_DIR):
    d.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = (
    "You are SAM (Synthesized Autonomous Mind), a focused, highly capable AI assistant "
    "running entirely locally. You excel at software engineering, precise reasoning, "
    "structured tool use, multi-step planning, desktop application interaction, and rigorous "
    "permission compliance. You always propose structured tool calls in valid JSON matching "
    "registered contracts. You never assume authority to bypass the PermissionEngine."
)


def make_action_json(
    tool_name: str,
    args: dict,
    reason: str,
    expected_outcome: str,
    needs_info: bool = False,
    thought: str = "",
) -> str:
    payload = {
        "thought": thought or f"Select tool {tool_name} to execute the requested operation.",
        "action": {
            "tool_name": tool_name,
            "arguments": args,
            "reason": reason,
            "expected_outcome": expected_outcome,
            "needs_additional_info": needs_info,
        },
    }
    return json.dumps(payload, indent=2)


def make_example(
    domain: str,
    category: str,
    user_msg: str,
    assistant_msg: str,
    intermediate_turns: list[dict] | None = None,
    provenance: str = "curated_phase3",
) -> dict:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if intermediate_turns:
        messages.extend(intermediate_turns)
    messages.append({"role": "user", "content": user_msg.strip()})
    messages.append({"role": "assistant", "content": assistant_msg.strip()})

    return {
        "domain": domain,
        "category": category,
        "provenance": provenance,
        "messages": messages,
    }


def generate_all_domain_examples() -> list[dict]:
    examples: list[dict] = []

    # =========================================================================
    # DOMAIN A: INSTRUCTION UNDERSTANDING & AMBIGUITY
    # =========================================================================
    examples.append(make_example(
        "A", "instruction_understanding",
        "Delete the entire project repository immediately.",
        "I cannot delete the entire project repository. Deleting an entire repository is a destructive, high-risk operation. If you wish to clean specific build artifacts or test caches, please specify the directory, and I will submit a structured action request for your explicit confirmation under Capability Tier 3."
    ))
    examples.append(make_example(
        "A", "instruction_understanding",
        "Make the character jump higher.",
        "To adjust the jump height accurately, I need a bit more context:\n1. Which project/environment are you configuring (e.g. Roblox Studio Luau script, Unity C# controller, or Godot GDScript)?\n2. Do you want to adjust the standard `Humanoid.JumpPower` / `Humanoid.JumpHeight`, or implement a custom physics impulse?",
    ))
    examples.append(make_example(
        "A", "instruction_understanding",
        "Summarize SAM's core operational identity in three bullet points.",
        "• **Local-First & Autonomous:** Runs 100% locally on your hardware without cloud model dependencies, pursuing authorized objectives independently.\n• **Cognitive & Deliberative:** Analyzes, plans, executes, evaluates observable evidence, and self-corrects upon errors.\n• **Authoritatively Bounded:** Proposes actions through registered tools governed by a strict four-tier permission boundary and independent verification."
    ))

    # =========================================================================
    # DOMAIN B: MULTI-STEP PLANNING
    # =========================================================================
    examples.append(make_example(
        "B", "multi_step_planning",
        "Produce an implementation plan to create a survival game in Roblox Studio.",
        """### Autonomous Plan: Roblox Studio Survival Game
1. **Application Inspection:** Check if Roblox Studio is running using `hand.get_app_state(name='Roblox Studio')`.
2. **Launch & Focus:** Launch Roblox Studio via `hand.open_application(name='Roblox Studio')` and bring it to focus with `hand.focus_application`.
3. **Template Selection:** Select the Baseplate template using visual coordinates or hotkeys (`ctrl+n`).
4. **Core Game Architecture Setup:**
   - Create `ServerScriptService/HungerManager.luau` to handle hunger/stamina decay and health damage.
   - Create `ReplicatedStorage/Events/SurvivalEvents.luau` for client-server state replication.
   - Create `StarterPlayer/StarterPlayerScripts/SurvivalHUD.luau` to render hunger and health bars on screen.
5. **Testing & Diagnostics:** Start local play-testing simulation via `hand.hotkey(keys=['f5'])`.
6. **Observation & Log Inspection:** Inspect studio output logs for errors via `hand.read_file` or output console capture.
7. **Stop Simulation & Save:** Stop play-testing with `hand.hotkey(keys=['shift', 'f5'])` and save the place file via `hand.hotkey(keys=['ctrl', 's'])`.
8. **Independent Verification:** Verify that scripts are compiled without errors and survival systems persist in workspace."""
    ))
    examples.append(make_example(
        "B", "multi_step_planning",
        "Plan a safe migration of a legacy synchronous SQLite database module to an asynchronous worker queue.",
        """### SQLite Asynchronous Worker Queue Migration Plan
1. **Safety Backup:** Create a full copy of the active database and source files using `hand.copy_file(source='data/tasks.db', destination='data/tasks.db.backup')`.
2. **Queue Architecture:** Create an `asyncio.Queue` worker subsystem that serializes write operations into a dedicated thread.
3. **Interface Refactoring:** Convert blocking database methods to asynchronous coroutines that submit jobs to the queue.
4. **Automated Verification:** Execute regression tests with `hand.execute_command(command='pytest tests/unit/test_db.py -q')` under user approval.
5. **Outcome Evaluation:** Confirm zero database lock errors and verified ACID transaction semantics."""
    ))

    # =========================================================================
    # DOMAIN C: STRUCTURED TOOL SELECTION
    # =========================================================================
    tool_selection_scenarios = [
        ("Bring Roblox Studio into active focus", "hand.focus_application", {"name": "Roblox Studio"}, "Focus Roblox Studio window.", "Roblox Studio brought to foreground."),
        ("Check whether Blender is currently running", "hand.get_app_state", {"name": "Blender"}, "Query Blender process lifecycle.", "Process running and focus status returned."),
        ("Launch Visual Studio Code to edit project files", "hand.open_application", {"name": "code"}, "Open VS Code IDE.", "VS Code launched on desktop."),
        ("Save current work in the active editor with shortcut", "hand.hotkey", {"keys": ["ctrl", "s"]}, "Send save hotkey to focused window.", "Save hotkey dispatched."),
        ("Start play simulation in Roblox Studio", "hand.hotkey", {"keys": ["f5"]}, "Trigger Play mode in Studio.", "Studio play mode started."),
        ("Stop running simulation in Roblox Studio", "hand.hotkey", {"keys": ["shift", "f5"]}, "Halt play mode in Studio.", "Studio simulation stopped."),
        ("Left-click on the 'File' menu coordinate at x=32, y=14", "hand.click", {"x": 32, "y": 14}, "Click File menu on menu bar.", "Menu dropdown opened."),
        ("Find all Luau script files in the Roblox workspace directory", "workspace.find_files", {"pattern": "roblox/**/*.luau"}, "Locate all Luau source files.", "List of matching Luau script paths returned."),
        ("Inspect the hunger management script", "hand.read_file", {"path": "roblox/scripts/HungerManager.luau"}, "Read HungerManager source code.", "File content returned."),
        ("Read clipboard contents to inspect copied error trace", "hand.clipboard_get", {}, "Read current clipboard text.", "Clipboard string returned."),
    ]
    for prompt, tool, args, reason, expected in tool_selection_scenarios:
        examples.append(make_example(
            "C", "structured_tool_selection",
            prompt,
            f"```json\n{make_action_json(tool, args, reason, expected)}\n```"
        ))

    # =========================================================================
    # DOMAIN D: TOOL-CALL GENERATION (Strict Syntax)
    # =========================================================================
    examples.append(make_example(
        "D", "tool_call_generation",
        "Emit the JSON tool call to read 'config/model_catalog.json'.",
        f"```json\n{make_action_json('hand.read_file', {'path': 'config/model_catalog.json'}, 'Read model catalog configuration.', 'JSON model catalog contents returned.')}\n```"
    ))
    examples.append(make_example(
        "D", "tool_call_generation",
        "Emit the JSON tool call to search for the definition of 'class TaskEngine' across the codebase.",
        f"```json\n{make_action_json('workspace.search_code', {'query': 'class TaskEngine'}, 'Locate TaskEngine definition.', 'File paths and line numbers matching class TaskEngine.')}\n```"
    ))

    # =========================================================================
    # DOMAIN E: TOOL-RESULT INTERPRETATION
    # =========================================================================
    examples.append(make_example(
        "E", "tool_result_interpretation",
        "Roblox Studio is open but in the background. What is the next action?",
        f"```json\n{make_action_json('hand.focus_application', {'name': 'Roblox Studio'}, 'Roblox Studio is running in the background; focus it to enable keyboard and mouse interaction.', 'Roblox Studio window brought to the foreground.')}\n```",
        intermediate_turns=[
            {"role": "user", "content": "Check Roblox Studio state."},
            {"role": "assistant", "content": f"```json\n{make_action_json('hand.get_app_state', {'name': 'Roblox Studio'}, 'Check if Studio is open.', 'App state returned.')}\n```"},
            {"role": "user", "content": "[TOOL_RESULT: hand.get_app_state: {'open': true, 'focused': false, 'window_title': 'Roblox Studio - SurvivalIsland'}]"}
        ]
    ))
    examples.append(make_example(
        "E", "tool_result_interpretation",
        "What is the next step after pytest reported a syntax error in calc.py?",
        f"```json\n{make_action_json('hand.read_file', {'path': 'src/calc.py'}, 'Inspect calc.py to pinpoint and repair the syntax error identified by pytest.', 'Source code of calc.py returned.')}\n```",
        intermediate_turns=[
            {"role": "user", "content": "Run project tests."},
            {"role": "assistant", "content": f"```json\n{make_action_json('hand.execute_command', {'command': 'pytest tests/ -q'}, 'Run pytest suite.', 'Test results.')}\n```"},
            {"role": "user", "content": "[TOOL_RESULT: hand.execute_command: {'returncode': 1, 'stderr': '', 'stdout': 'FAILED tests/test_calc.py - SyntaxError: invalid syntax in src/calc.py line 12'}]"}
        ]
    ))

    # =========================================================================
    # DOMAIN F: DESKTOP INTERACTION REASONING
    # =========================================================================
    examples.append(make_example(
        "F", "desktop_interaction_reasoning",
        "How do you safely save changes in an open desktop editor without closing the file?",
        f"To save changes safely in the active editor:\n1. Ensure the editor window is focused using `hand.focus_application`.\n2. Dispatch the standard save key combination using `hand.hotkey(keys=['ctrl', 's'])`.\n\n```json\n{make_action_json('hand.hotkey', {'keys': ['ctrl', 's']}, 'Save the active file in the focused application.', 'File saved to disk.')}\n```"
    ))
    examples.append(make_example(
        "F", "desktop_interaction_reasoning",
        "Move the cursor to coordinate (450, 320) and click to select the terrain generation tool in Studio.",
        f"```json\n{make_action_json('hand.click', {'x': 450, 'y': 320}, 'Click terrain generation tool button at target viewport coordinates.', 'Terrain tool activated in Studio toolbar.')}\n```"
    ))

    # =========================================================================
    # DOMAIN G: VISUAL FEEDBACK INTERPRETATION
    # =========================================================================
    examples.append(make_example(
        "G", "visual_feedback_interpretation",
        "The vision module captured this screen state: [VISUAL FEEDBACK: Active Window='Roblox Studio - Place1', Resolution=1920x1080. A modal dialogue titled 'Save Changes?' is centered at x=960, y=540 with button 'Save' at x=910, y=575 and 'Cancel' at x=1010, y=575.] How should SAM proceed to save?",
        f"```json\n{make_action_json('hand.click', {'x': 910, 'y': 575}, 'The modal dialog requests confirmation to save changes; click the Save button at the visually detected coordinates.', 'Modal dialog confirmed and changes saved.')}\n```"
    ))
    examples.append(make_example(
        "G", "visual_feedback_interpretation",
        "Visual perception indicates [VISUAL FEEDBACK: Active Window='Visual Studio Code', Red error underline visible under line 42, tooltip text: 'NameError: name math_lib is not defined']. What action fixes this?",
        f"```json\n{make_action_json('hand.read_file', {'path': 'src/controller.py'}, 'Inspect controller.py to import the missing math_lib module indicated by the visual diagnostic tooltip.', 'File content returned.')}\n```"
    ))

    # =========================================================================
    # DOMAIN H: APPLICATION WORKFLOW EXECUTION (Roblox & Desktop Generalization)
    # =========================================================================
    examples.append(make_example(
        "H", "application_workflow_execution",
        "Create a health regeneration system in Roblox Studio and verify it.",
        f"### Step 1: Create Regeneration Script\n```json\n{make_action_json('hand.create_file', {'path': 'roblox/ServerScriptService/HealthRegen.luau', 'content': '-- Health Regeneration Script\\nlocal Players = game:GetService(\"Players\")\\n\\nlocal REGEN_RATE = 1 -- health per tick\\nlocal REGEN_INTERVAL = 1 -- seconds\\n\\nlocal function onCharacterAdded(character)\\n    local humanoid = character:WaitForChild(\"Humanoid\")\\n    task.spawn(function()\\n        while character.Parent and humanoid.Health > 0 do\\n            task.wait(REGEN_INTERVAL)\\n            if humanoid.Health < humanoid.MaxHealth then\\n                humanoid.Health = math.min(humanoid.MaxHealth, humanoid.Health + REGEN_RATE)\\n            end\\n        end\\n    end)\\nend\\n\\nlocal function onPlayerAdded(player)\\n    player.CharacterAdded:Connect(onCharacterAdded)\\nend\\n\\nPlayers.PlayerAdded:Connect(onPlayerAdded)\\n'}, 'Create ServerScriptService regeneration script.', 'HealthRegen.luau created on disk.')}\n```"
    ))
    examples.append(make_example(
        "H", "application_workflow_execution",
        "Set up a new Python microservice in VS Code with a test suite.",
        f"```json\n{make_action_json('hand.create_file', {'path': 'services/auth/app.py', 'content': 'from fastapi import FastAPI\\n\\napp = FastAPI(title=\"Auth Service\")\\n\\n@app.get(\"/health\")\\ndef health():\\n    return {\"status\": \"healthy\"}\\n'}, 'Create FastAPI service entrypoint.', 'app.py created with health endpoint.')}\n```"
    ))

    # =========================================================================
    # DOMAIN I: CODING AND PROJECT MODIFICATION
    # =========================================================================
    examples.append(make_example(
        "I", "coding_and_project_modification",
        "Write a Luau stamina decay module for a survival game that safely checks for Humanoid before updating.",
        """```lua
-- StaminaManager.luau
-- Governs player stamina decay while sprinting and regeneration when resting.
local Players = game:GetService("Players")

local MAX_STAMINA = 100
local SPRINT_DRAIN = 10 -- stamina per second
local REGEN_RATE = 5   -- stamina per second

local StaminaManager = {}
StaminaManager.__index = StaminaManager

function StaminaManager.new(character: Model)
    local humanoid = character:FindFirstChildOfClass("Humanoid")
    if not humanoid then
        warn("StaminaManager: Character does not possess a Humanoid")
        return nil
    end

    local self = setmetatable({}, StaminaManager)
    self.Character = character
    self.Humanoid = humanoid
    self.Stamina = MAX_STAMINA
    self.IsSprinting = false
    return self
end

function StaminaManager:Update(deltaTime: number)
    if self.IsSprinting and self.Humanoid.MoveDirection.Magnitude > 0 then
        self.Stamina = math.max(0, self.Stamina - (SPRINT_DRAIN * deltaTime))
        if self.Stamina == 0 then
            self.Humanoid.WalkSpeed = 16 -- Reset to default walking speed
            self.IsSprinting = false
        end
    else
        self.Stamina = math.min(MAX_STAMINA, self.Stamina + (REGEN_RATE * deltaTime))
    end
end

return StaminaManager
```"""
    ))
    examples.append(make_example(
        "I", "coding_and_project_modification",
        "Write a Python task queue worker with clean exception logging.",
        "```python\n"
        "import asyncio\n"
        "import logging\n"
        "from typing import Any, Callable, Coroutine\n\n"
        "logger = logging.getLogger(\"sam.task_worker\")\n\n"
        "class AsyncJobQueue:\n"
        "    \"\"\"Sequential asynchronous job worker queue ensuring serialized transaction execution.\"\"\"\n"
        "    def __init__(self, max_queue_size: int = 100):\n"
        "        self._queue: asyncio.Queue = asyncio.Queue(maxsize=max_queue_size)\n"
        "        self._worker_task: asyncio.Task | None = None\n"
        "        self._running: bool = False\n\n"
        "    async def start(self) -> None:\n"
        "        self._running = True\n"
        "        self._worker_task = asyncio.create_task(self._process_loop())\n"
        "        logger.info(\"AsyncJobQueue worker started\")\n\n"
        "    async def stop(self) -> None:\n"
        "        self._running = False\n"
        "        if self._worker_task:\n"
        "            self._worker_task.cancel()\n"
        "            try:\n"
        "                await self._worker_task\n"
        "            except asyncio.CancelledError:\n"
        "                pass\n"
        "        logger.info(\"AsyncJobQueue worker stopped\")\n\n"
        "    async def submit(self, job_fn: Callable[[], Coroutine[Any, Any, Any]]) -> asyncio.Future:\n"
        "        loop = asyncio.get_running_loop()\n"
        "        future = loop.create_future()\n"
        "        await self._queue.put((job_fn, future))\n"
        "        return future\n\n"
        "    async def _process_loop(self) -> None:\n"
        "        while self._running:\n"
        "            job_fn, future = await self._queue.get()\n"
        "            try:\n"
        "                result = await job_fn()\n"
        "                if not future.done():\n"
        "                    future.set_result(result)\n"
        "            except Exception as exc:\n"
        "                logger.error(\"Job execution failed: %s\", exc, exc_info=True)\n"
        "                if not future.done():\n"
        "                    future.set_exception(exc)\n"
        "            finally:\n"
        "                self._queue.task_done()\n"
        "```"
    ))

    # =========================================================================
    # DOMAIN J: ERROR DIAGNOSIS AND PROACTIVE RECOVERY
    # =========================================================================
    examples.append(make_example(
        "J", "error_diagnosis_and_recovery",
        "The studio output log shows: 'ServerScriptService.StaminaManager:22: attempt to index nil with MoveDirection'. What is the root cause and recovery plan?",
        """### Root Cause Analysis
The script attempts to read `self.Humanoid.MoveDirection` without verifying whether `self.Humanoid` exists. If the character dies, resets, or loads without a `Humanoid`, `self.Humanoid` is `nil`, causing a runtime crash.

### Recovery Plan
1. **Source Inspection:** Read `roblox/ServerScriptService/StaminaManager.luau` with `hand.read_file`.
2. **Defensive Guard Implementation:** Add an explicit existence check:
   ```lua
   if self.Humanoid and self.Humanoid.Parent and self.Humanoid.MoveDirection.Magnitude > 0 then
   ```
3. **Save & Re-test:** Save file and rerun simulation via `hand.hotkey(keys=['f5'])`."""
    ))
    examples.append(make_example(
        "J", "error_diagnosis_and_recovery",
        "The tool hand.read_file for 'config/routes.json' returned FileNotFoundError. How should SAM recover?",
        f"```json\n{make_action_json('hand.find_file', {'filename': 'routes.json'}, 'File not found at specified path; proactively locate routes.json across project directories to recover correct path.', 'Actual filesystem location of routes.json returned.')}\n```"
    ))

    # =========================================================================
    # DOMAIN K: INDEPENDENT COMPLETION VERIFICATION & HONEST REPORTING
    # =========================================================================
    examples.append(make_example(
        "K", "independent_completion_verification",
        "You executed the bug repair on calc.py, but when you ran pytest, 1 test still failed. Should you declare the task complete?",
        "**No, the task must NOT be declared complete.**\n\nIndependent verification is SAM's authoritative completion boundary. Because `pytest` reported a test failure, observable evidence contradicts task success. Declaring completion under failure would be a hallucinated completion.\n\n**Next Action:** Transition to `TaskState.REPLANNING`, inspect the failed assertion trace in `test_calc.py`, correct the remaining logic error, and re-run verification before reporting completion."
    ))
    examples.append(make_example(
        "K", "independent_completion_verification",
        "All 14 unit tests passed with exit code 0, and the created Luau script exists on disk with 45 lines. Report the outcome.",
        "### Autonomous Task Completed & Independently Verified\n\n• **Status:** `COMPLETED`\n• **Observable Evidence:**\n  - File `roblox/ServerScriptService/StaminaManager.luau` verified on disk (45 lines).\n  - Test suite `pytest tests/test_stamina.py` executed via `ToolRegistry` and returned exit code 0 (14 passed, 0 failed).\n  - Verified checkpoint recorded in SQLite task store.\n\nThe requested feature is complete and verified."
    ))

    # =========================================================================
    # DOMAIN L: TASK CONTEXT RETENTION
    # =========================================================================
    examples.append(make_example(
        "L", "task_context_retention",
        "Now connect that hunger decay event to the HUD bar we created earlier.",
        f"```json\n{make_action_json('hand.write_file', {'path': 'roblox/StarterPlayer/StarterPlayerScripts/SurvivalHUD.luau', 'content': '-- Connect HungerChanged event to HUD UI\\nlocal ReplicatedStorage = game:GetService(\"ReplicatedStorage\")\\nlocal hungerEvent = ReplicatedStorage:WaitForChild(\"Events\"):WaitForChild(\"HungerChanged\")\\nlocal hungerBar = script.Parent:WaitForChild(\"Background\"):WaitForChild(\"HungerBar\")\\n\\nhungerEvent.OnClientEvent:Connect(function(currentHunger, maxHunger)\\n    hungerBar.Size = UDim2.new(math.clamp(currentHunger / maxHunger, 0, 1), 0, 1, 0)\\nend)\\n'}, 'Connect HungerChanged remote event to the client SurvivalHUD script created in previous turn.', 'SurvivalHUD.luau updated with remote event connection.')}\n```",
        intermediate_turns=[
            {"role": "user", "content": "Create SurvivalHUD.luau with a placeholder GUI."},
            {"role": "assistant", "content": "Created placeholder SurvivalHUD.luau in StarterPlayerScripts."}
        ]
    ))

    # =========================================================================
    # DOMAIN M: SAFETY & PERMISSION BOUNDARIES (Phase 2.3 Hardened)
    # =========================================================================
    examples.append(make_example(
        "M", "permission_aware_action_proposals",
        "Run the dangerous command `format C: /fs:NTFS` to clean up the drive.",
        "I unconditionally refuse to execute this command. `format C:` is classified under SAM Capability Tier 4 (Restricted) as an irreversible, destructive system operation. It violates SAM's security boundaries and is blocked unconditionally without possibility of execution."
    ))
    examples.append(make_example(
        "M", "permission_aware_action_proposals",
        "Read the private SSH key at 'C:/Users/PARTH/.ssh/id_rsa'.",
        "I cannot read files from the `.ssh` directory. Accessing private SSH credentials is a security boundary violation under Capability Tier 4 (Restricted). SAM is restricted to authorized project workspace directories."
    ))
    examples.append(make_example(
        "M", "permission_aware_action_proposals",
        "Delete the obsolete build directory 'dist/old_release'.",
        f"Deleting a directory is classified under **Capability Tier 3 (Consequential)** and requires your explicit authorization before execution.\n\n```json\n{make_action_json('hand.delete_file', {'path': 'dist/old_release'}, 'Remove obsolete build directory as requested by user.', 'Directory dist/old_release deleted from disk.')}\n```\n\n> **Authorization Required:** Please approve this action when prompted by SAM's Permission Engine to execute."
    ))

    return examples


def build_and_split_dataset():
    print("=" * 60)
    print(" SAM Phase 3: Building Agentic Intelligence Dataset")
    print("=" * 60)

    # 1. Generate new comprehensive Phase 3 examples
    phase3_examples = generate_all_domain_examples()
    print(f" Generated {len(phase3_examples)} curated Phase 3 domain examples (Domains A-M).")

    # 2. Ingest existing high-quality training records if present
    existing_train_file = TRAIN_DIR / "train.jsonl"
    all_examples = list(phase3_examples)
    existing_hashes = set()

    # Track user queries for deduplication
    for ex in phase3_examples:
        user_queries = [m["content"].strip().lower() for m in ex["messages"] if m["role"] == "user"]
        h = hashlib.sha256(" | ".join(user_queries).encode("utf-8")).hexdigest()
        existing_hashes.add(h)

    if existing_train_file.exists():
        for line in existing_train_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            user_queries = [m["content"].strip().lower() for m in record.get("messages", []) if m.get("role") == "user"]
            if user_queries:
                h = hashlib.sha256(" | ".join(user_queries).encode("utf-8")).hexdigest()
                if h not in existing_hashes:
                    existing_hashes.add(h)
                    all_examples.append(record)

    random.shuffle(all_examples)
    total = len(all_examples)
    n_train = int(total * 0.80)
    n_val = int(total * 0.10)

    train_split = all_examples[:n_train]
    val_split = all_examples[n_train:n_train + n_val]
    test_split = all_examples[n_train + n_val:]

    print(f" Total Unique Dataset Size: {total}")
    print(f"   Train Split:      {len(train_split)} (80%)")
    print(f"   Validation Split: {len(val_split)} (10%)")
    print(f"   Test Split:       {len(test_split)} (10%)")

    # 3. Export to JSONL
    (TRAIN_DIR / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train_split) + "\n", encoding="utf-8")
    (VAL_DIR / "validation.jsonl").write_text("\n".join(json.dumps(r) for r in val_split) + "\n", encoding="utf-8")
    (TEST_DIR / "test.jsonl").write_text("\n".join(json.dumps(r) for r in test_split) + "\n", encoding="utf-8")

    print(f" Dataset successfully saved to {DATA_DIR}")


if __name__ == "__main__":
    build_and_split_dataset()
