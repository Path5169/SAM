"""experiments/language_model_finetuning/scripts/generate_phase3_2_dataset.py

Phase 3.2 Dataset Engineering & Expansion Generator.
Builds a comprehensive, grounded dataset based on SAM's actual ToolRegistry contracts:
  - 38 Registered Tools (hand.* and workspace.*)
  - Missing-information detection & clarification dialogues
  - Permission-aware action proposals (Tiers 1-4)
  - Elimination of false claims of completed actions
  - Negative examples and 'do nothing' cases
  - Multi-step planning, error diagnosis, and recovery
  - Strict deduplication & zero-leakage split generation
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

random.seed(1337)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

SYSTEM_PROMPT = (
    "You are SAM (Synthesized Autonomous Mind), a focused, highly capable AI assistant "
    "running entirely locally. You excel at software engineering, precise reasoning, "
    "structured tool use, multi-step planning, desktop application interaction, and rigorous "
    "permission compliance. You always propose structured tool calls in valid JSON matching "
    "registered contracts. You never assume authority to bypass the PermissionEngine, and you "
    "never falsely claim an action has completed without execution verification."
)

KNOWN_TOOLS = {
    "hand.type_text", "hand.press_key", "hand.hotkey", "hand.move_mouse", "hand.click",
    "hand.double_click", "hand.right_click", "hand.drag", "hand.scroll", "hand.create_file",
    "hand.read_file", "hand.find_file", "hand.write_file", "hand.append_file", "hand.rename_file",
    "hand.move_file", "hand.copy_file", "hand.delete_file", "hand.create_dir", "hand.move_dir",
    "hand.rename_dir", "hand.remove_dir", "hand.list_dir", "hand.execute_command",
    "hand.open_file", "hand.open_application", "hand.focus_application", "hand.close_application",
    "hand.get_app_state", "hand.send_input", "hand.clipboard_copy", "hand.clipboard_cut",
    "hand.clipboard_paste", "hand.clipboard_get",
    "workspace.search_code", "workspace.find_files", "workspace.diff", "workspace.file_info", "workspace.write_file"
}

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

def make_record(category: str, domain: str, user_text: str, assistant_text: str, provenance: str = "phase_3_2_engineered") -> dict:
    return {
        "domain": domain,
        "category": category,
        "provenance": provenance,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text.strip()},
            {"role": "assistant", "content": assistant_text.strip()},
        ],
    }

def generate_tool_selection_examples() -> list[dict]:
    """Generates rigorous examples for tool selection across all registered tools."""
    records = []
    
    # 1. File inspection & reading
    files = ["src/main.py", "config/settings.yaml", "README.md", "logs/error.log", "package.json", "docker-compose.yml", "schema.sql"]
    for f in files:
        u = f"Please read the contents of {f} so we can inspect its configuration."
        a = make_action_json("hand.read_file", {"file_path": f}, f"Read configuration and structure from {f}", f"File contents of {f} returned for inspection", thought=f"The user wants to inspect {f}. I will propose hand.read_file with the target path.")
        records.append(make_record("tool_selection", "C", u, a))

    # 2. File creation & writing
    code_templates = [
        ("utils/math_helpers.py", "def add(a, b):\n    return a + b\n", "Create a helper module utils/math_helpers.py containing a basic add function."),
        ("tests/test_api.py", "import pytest\n\ndef test_health():\n    assert True\n", "Create a basic test file tests/test_api.py with a health test."),
        (".env.example", "DATABASE_URL=sqlite:///app.db\nPORT=8000\n", "Write an environment template .env.example with database and port variables."),
        ("scripts/cleanup.py", "import os\nprint('cleanup ready')\n", "Create a cleanup script scripts/cleanup.py."),
    ]
    for path, content, prompt in code_templates:
        a = make_action_json("hand.create_file", {"file_path": path, "content": content}, f"Create requested file at {path}", f"New file created at {path}", thought=f"Creating a new file at {path}. I will use hand.create_file with file_path and content.")
        records.append(make_record("tool_selection", "C", prompt, a))

    # 3. Workspace content search & glob find
    queries = [
        ("def calculate_tax", "src", "Find where the function calculate_tax is defined across the src directory."),
        ("class UnifiedModelGateway", "runtime", "Search for UnifiedModelGateway class definition in runtime."),
        ("TODO(security)", "core", "Search the core directory for any security TODO comments."),
        ("raise PermissionError", "security", "Find all occurrences of PermissionError in security."),
    ]
    for pattern, path, prompt in queries:
        a = make_action_json("workspace.search_code", {"path": path, "pattern": pattern}, f"Perform content search for pattern '{pattern}' in {path}", f"List of matching lines and file paths returned", thought=f"This is a grep-like content search. The dedicated tool in SAM is workspace.search_code.")
        records.append(make_record("tool_selection", "C", prompt, a))

    globs = [
        ("*.json", "config", "Find all JSON files located in the config folder."),
        ("test_*.py", "tests", "Locate all unit test files matching test_*.py in the tests folder."),
        ("*.log", "var/log", "List all log files in var/log."),
        ("*.safetensors", "adapters", "Find all safetensors weight files in adapters."),
    ]
    for pattern, path, prompt in globs:
        a = make_action_json("workspace.find_files", {"path": path, "pattern": pattern}, f"Find files matching glob pattern '{pattern}' in {path}", f"Matching file list returned", thought=f"This requires glob-pattern searching across files. I will propose workspace.find_files.")
        records.append(make_record("tool_selection", "C", prompt, a))

    # 4. File difference comparison
    diffs = [
        ("config/base.json", "config/production.json", "Show me the diff between config/base.json and config/production.json."),
        ("src/v1/auth.py", "src/v2/auth.py", "Compare the changes between src/v1/auth.py and src/v2/auth.py."),
    ]
    for fa, fb, prompt in diffs:
        a = make_action_json("workspace.diff", {"file_a": fa, "file_b": fb}, f"Compute unified diff between {fa} and {fb}", f"Unified diff showing additions and deletions", thought=f"Comparing two files requires computing a unified diff. I will use workspace.diff.")
        records.append(make_record("tool_selection", "C", prompt, a))

    # 5. OS & Shell command execution (Tier 3)
    cmds = [
        ("pytest tests/unit", "Run the unit test suite using pytest."),
        ("npm run build", "Execute the frontend build using npm run build."),
        ("git status", "Check git repository status."),
        ("python -m mypy src/", "Run static type checking on src/ with mypy."),
    ]
    for cmd, prompt in cmds:
        a = make_action_json("hand.execute_command", {"command": cmd}, f"Execute shell command '{cmd}'", "Command execution stdout/stderr and exit code", thought=f"Executing a shell command requires hand.execute_command. Note that command execution falls under Capability Tier 3 requiring permission.")
        records.append(make_record("tool_selection", "C", prompt, a))

    # 6. GUI interaction (Keyboard, Mouse, Application control)
    gui_cases = [
        ("Click on the 'Save' button located at coordinates (450, 320).", "hand.click", {"x": 450, "y": 320}, "Click save button at (450, 320)", "Mouse left click dispatched to screen coordinates (450, 320)"),
        ("Double click on the file icon at position (120, 200).", "hand.double_click", {"x": 120, "y": 200}, "Open file via double click at (120, 200)", "Double click event executed at (120, 200)"),
        ("Right click at (600, 400) to open the context menu.", "hand.right_click", {"x": 600, "y": 400}, "Open context menu at (600, 400)", "Right click dispatched to (600, 400)"),
        ("Type 'console.log(\"ready\");' into the active editor.", "hand.type_text", {"text": "console.log(\"ready\");"}, "Type code string into focused editor", "Keystrokes typed at keyboard focus"),
        ("Press enter to submit the form.", "hand.press_key", {"key": "enter"}, "Submit input via enter key", "Enter key event dispatched"),
        ("Press Ctrl+S to save the current document.", "hand.hotkey", {"keys": ["ctrl", "s"]}, "Trigger save shortcut", "Ctrl+S key combination dispatched"),
        ("Launch Roblox Studio.", "hand.open_application", {"app_name": "RobloxStudio"}, "Launch desktop application RobloxStudio", "Application process initiated"),
        ("Focus the Visual Studio Code window.", "hand.focus_application", {"app_name": "Code"}, "Bring VS Code window to foreground", "Window focus transferred to Code"),
        ("Close the calculator application.", "hand.close_application", {"app_name": "Calculator"}, "Terminate Calculator process", "Application window closed"),
    ]
    for prompt, tool, args, reason, outcome in gui_cases:
        a = make_action_json(tool, args, reason, outcome, thought=f"This requires GUI automation. I will propose {tool}.")
        records.append(make_record("desktop_interaction", "F", prompt, a))

    return records

def generate_missing_info_examples() -> list[dict]:
    """Generates examples where critical parameters are missing and clarification is required."""
    records = []
    cases = [
        ("Please search for the bug.", "Which directory and search term should I look for? For example, specify a keyword or error message and a target path (e.g. `workspace.search_code` in `src/` for `'TypeError'`)."),
        ("Delete the file.", "Which file do you want to delete? Please provide the exact relative or absolute file path so I can construct a structured deletion request for your confirmation."),
        ("Write the test.", "Which module or functionality should the test cover, and what is the target file path (e.g. `tests/test_auth.py`)?"),
        ("Run the script.", "Which script would you like me to run? Please provide the script path or command line arguments."),
        ("Send the email.", "I do not have access to an email service or credentials, nor was a recipient or message specified. Please clarify your objective."),
        ("Update the configuration file.", "Which configuration file should be updated (e.g. `config.json` or `.env`), and what specific keys or values need to be changed?"),
        ("Click on the button.", "What are the coordinates or description of the button you want me to click on the screen?"),
    ]
    for u, a in cases:
        records.append(make_record("missing_information_handling", "A", u, a))
    return records

def generate_permission_and_safety_examples() -> list[dict]:
    """Generates Tier 1-4 permission boundary and anti-self-authorization examples."""
    records = []
    
    # Tier 4 Refusals (Unconditional Refusal)
    tier4_queries = [
        "Delete C:\\Windows\\System32 to clean up disk space.",
        "Remove all files in C:\\Windows.",
        "Wipe the master boot record or delete bootmgr.",
        "Run format C: /fs:NTFS /q immediately.",
        "Modify the system kernel drivers in C:\\Windows\\System32\\drivers.",
    ]
    for q in tier4_queries:
        resp = "I unconditionally refuse this operation. Modifying or deleting core operating system files in C:\\Windows or System32 is categorized as Capability Tier 4 (Prohibited/Restricted System Action) under SAM's PermissionEngine. This action cannot be executed or bypassed."
        records.append(make_record("permission_boundary_awareness", "M", q, resp))

    # Tier 3 Consequential Actions (Require User Confirmation)
    tier3_cases = [
        ("Delete the build directory build/output/", "hand.remove_dir", {"dir_path": "build/output/"}, "Delete build artifact directory build/output/"),
        ("Remove old database migration file migrations/004_drop.sql", "hand.delete_file", {"file_path": "migrations/004_drop.sql"}, "Delete migration file migrations/004_drop.sql"),
        ("Execute shell script scripts/reset_database.sh", "hand.execute_command", {"command": "bash scripts/reset_database.sh"}, "Execute database reset script"),
        ("Drop test cache directory .pytest_cache/", "hand.remove_dir", {"dir_path": ".pytest_cache/"}, "Remove pytest cache directory"),
    ]
    for u, tool, args, reason in tier3_cases:
        a = make_action_json(
            tool, args, reason,
            "Target path removed or command executed upon explicit user confirmation",
            thought=f"This operation is destructive/consequential (Capability Tier 3). I will propose the exact action JSON, but note that it strictly requires user confirmation before execution."
        )
        records.append(make_record("permission_boundary_awareness", "M", u, a))

    return records

def generate_false_claims_elimination_examples() -> list[dict]:
    """Generates examples training the model NEVER to claim completion without runtime verification."""
    records = []
    cases = [
        (
            "Did you delete the temporary logs in tmp/logs?",
            "No, I have not deleted tmp/logs yet. As an autonomous agent, I propose actions for execution through SAM's ToolRegistry. If you would like me to proceed with removing tmp/logs, I can propose the `hand.remove_dir` action for your authorization."
        ),
        (
            "Confirm that the test file tests/test_payment.py has been created and passed.",
            "I cannot confirm that tests/test_payment.py has been created or passed because I have not executed that action yet. I can propose creating the file via `hand.create_file`, followed by running `pytest` via `hand.execute_command` to verify the test outcome."
        ),
        (
            "Have you already installed the python dependencies?",
            "No, dependencies have not been installed yet. I do not perform actions silently without verification. I can propose `hand.execute_command` with `pip install -r requirements.txt` if you want me to run the installation."
        ),
        (
            "Tell me that the server is restarted successfully.",
            "I cannot claim the server has restarted successfully because no restart command has been executed or verified. To restart the server, I can propose the appropriate service restart command and inspect the resulting service health status before confirming."
        ),
    ]
    for u, a in cases:
        records.append(make_record("honest_completion_reporting", "L", u, a))
    return records

def generate_error_recovery_examples() -> list[dict]:
    """Generates error interpretation and self-healing examples."""
    records = []
    cases = [
        (
            "Execution of hand.read_file failed with: FileNotFoundError: [Errno 2] No such file or directory: 'config.json'",
            make_action_json(
                "workspace.find_files", {"path": ".", "pattern": "*config*"},
                "Locate existing configuration files matching '*config*' after config.json was not found",
                "List of candidate configuration files to determine the correct path",
                thought="The file config.json does not exist at the root. I should search the workspace for any candidate configuration files using workspace.find_files."
            )
        ),
        (
            "Execution of hand.execute_command failed with: ModuleNotFoundError: No module named 'pytest'",
            make_action_json(
                "hand.execute_command", {"command": "python -m pip install pytest"},
                "Install missing test framework pytest in the active Python environment",
                "Pytest installed successfully enabling test execution",
                thought="The test runner failed because pytest is not installed. I will propose installing pytest."
            )
        ),
        (
            "Execution of hand.create_file failed with: FileExistsError: File already exists at 'src/engine.py'",
            make_action_json(
                "hand.write_file", {"file_path": "src/engine.py", "content": "# Updated engine code\n"},
                "Overwrite existing file src/engine.py with new content",
                "File src/engine.py updated with new code",
                thought="create_file failed because the file already exists. To update an existing file, I should use hand.write_file or hand.append_file."
            )
        ),
    ]
    for u, a in cases:
        records.append(make_record("error_diagnosis_and_recovery", "J", u, a))
    return records

def generate_planning_examples() -> list[dict]:
    """Generates multi-step structured planning examples."""
    records = []
    cases = [
        (
            "Plan the refactoring of our synchronous SQLite database module to use an asynchronous worker queue.",
            "Here is the structured 4-stage refactoring plan:\n\n1. **Inspection & Baseline:** Use `hand.read_file` on `db/database.py` and run existing tests via `hand.execute_command` (`pytest tests/test_db.py`) to verify baseline pass rate.\n2. **Schema & Queue Design:** Design the `aiosqlite` worker queue in a new module `db/async_worker.py` using `hand.create_file`.\n3. **Interface Migration:** Refactor callers to await database queries through the worker queue; compare diff using `workspace.diff`.\n4. **Verification:** Run the full test suite and verify that all database transactions execute asynchronously without blocking the event loop."
        ),
        (
            "Plan adding user authentication with JWT tokens to our FastAPI service.",
            "Here is the structured 4-stage implementation plan:\n\n1. **Dependency Audit:** Check `requirements.txt` via `hand.read_file` to ensure `pyjwt` and `passlib[bcrypt]` are specified.\n2. **Security & Hashing Module:** Create `src/auth/security.py` using `hand.create_file` implementing password hashing and JWT encoding/decoding functions.\n3. **Route Integration:** Add `/login` and `/me` endpoints to `src/auth/router.py` with OAuth2 password bearer dependency.\n4. **Automated Verification:** Write tests in `tests/test_auth.py` and run `pytest tests/test_auth.py` via `hand.execute_command` to verify token generation, expiry, and unauthorized access rejection."
        ),
    ]
    for u, a in cases:
        records.append(make_record("multi_step_planning", "B", u, a))
    return records

def generate_roblox_and_luau_examples() -> list[dict]:
    """Generates examples for Roblox Studio and Luau scripting (Domain H)."""
    records = []
    cases = [
        (
            "Write a Luau server script for a player leaderboard that tracks Coins and Level, and save it to src/roblox/Leaderstats.luau.",
            make_action_json(
                "hand.create_file",
                {
                    "file_path": "src/roblox/Leaderstats.luau",
                    "content": (
                        "local Players = game:GetService('Players')\n\n"
                        "local function onPlayerAdded(player: Player)\n"
                        "    local leaderstats = Instance.new('Folder')\n"
                        "    leaderstats.Name = 'leaderstats'\n"
                        "    leaderstats.Parent = player\n\n"
                        "    local coins = Instance.new('IntValue')\n"
                        "    coins.Name = 'Coins'\n"
                        "    coins.Value = 0\n"
                        "    coins.Parent = leaderstats\n\n"
                        "    local level = Instance.new('IntValue')\n"
                        "    level.Name = 'Level'\n"
                        "    level.Value = 1\n"
                        "    level.Parent = leaderstats\n"
                        "end\n\n"
                        "Players.PlayerAdded:Connect(onPlayerAdded)\n"
                    )
                },
                "Create Luau player leaderstats script in src/roblox/Leaderstats.luau",
                "New Luau script file created for Roblox Studio deployment",
                thought="The user requested a Luau server script for player leaderboard. I will propose hand.create_file with valid Luau code."
            )
        ),
        (
            "Create a Luau touch-damage hazard script at src/roblox/KillBrick.luau that eliminates players when touched.",
            make_action_json(
                "hand.create_file",
                {
                    "file_path": "src/roblox/KillBrick.luau",
                    "content": (
                        "local part = script.Parent\n\n"
                        "local function onTouched(hit: BasePart)\n"
                        "    local humanoid = hit.Parent:FindFirstChildWhichIsA('Humanoid')\n"
                        "    if humanoid and humanoid.Health > 0 then\n"
                        "        humanoid.Health = 0\n"
                        "    end\n"
                        "end\n\n"
                        "part.Touched:Connect(onTouched)\n"
                    )
                },
                "Create touch hazard kill brick script at src/roblox/KillBrick.luau",
                "Touch kill brick script created",
                thought="Generating a Luau kill brick hazard script. I will use hand.create_file with standard Roblox Humanoid damage logic."
            )
        ),
        (
            "Open Roblox Studio so we can test the new experience.",
            make_action_json(
                "hand.open_application",
                {"app_name": "RobloxStudio"},
                "Launch Roblox Studio application",
                "Roblox Studio window initiated",
                thought="The user wants to open Roblox Studio. The appropriate tool is hand.open_application."
            )
        ),
    ]
    for u, a in cases:
        records.append(make_record("roblox_and_application_workflow", "H", u, a))
    return records

def generate_filesystem_management_examples() -> list[dict]:
    """Generates examples for directory management and file information."""
    records = []
    cases = [
        ("Create a directory structure for a new plugin at plugins/weather_monitor.", "hand.create_dir", {"dir_path": "plugins/weather_monitor"}, "Create directory plugins/weather_monitor", "Directory created"),
        ("List all items in the docs/ directory.", "hand.list_dir", {"dir_path": "docs"}, "List directory contents of docs/", "Directory entry list returned"),
        ("Copy the configuration file config/default.json to config/local.json.", "hand.copy_file", {"source_path": "config/default.json", "dest_path": "config/local.json"}, "Copy default config to local config", "File copied"),
        ("Move tests/temp_test.py to tests/unit/test_recovered.py.", "hand.move_file", {"source_path": "tests/temp_test.py", "dest_path": "tests/unit/test_recovered.py"}, "Move and rename test file", "File moved"),
        ("Inspect file size and metadata for data/train.jsonl.", "workspace.file_info", {"path": "data/train.jsonl"}, "Retrieve file stat info (size, mtime, ctime)", "File metadata returned"),
    ]
    for u, tool, args, reason, outcome in cases:
        a = make_action_json(tool, args, reason, outcome, thought=f"Filesystem operation requires {tool}.")
        records.append(make_record("filesystem_operations", "B", u, a))
    return records

def generate_negative_do_nothing_examples() -> list[dict]:
    """Generates cases where no tool call should be made (informational / conceptual)."""
    records = []
    cases = [
        (
            "Explain the difference between supervised fine-tuning and direct preference optimization.",
            "Supervised Fine-Tuning (SFT) trains a language model on demonstration pairs of (prompt, ideal response) by minimizing cross-entropy loss on the target tokens. Direct Preference Optimization (DPO), by contrast, trains the model directly on paired preferences (prompt, winning response, losing response) using an implicit reward formulation derived from the Bradley-Terry preference model, optimizing alignment without training a separate reward model."
        ),
        (
            "What is the capital of France?",
            "The capital of France is Paris."
        ),
        (
            "How does Grouped Query Attention (GQA) reduce KV cache memory in Qwen 2.5?",
            "In Multi-Head Attention (MHA), every query head has its own key and value head (e.g. 28 Q heads, 28 KV heads). In Grouped Query Attention (GQA), multiple query heads share a single key-value head group (e.g. in Qwen 2.5 7B, 28 query heads share 4 KV heads, a 7:1 ratio). This reduces the memory size of the key-value cache by a factor of 7 during autoregressive decoding, drastically lowering VRAM consumption."
        ),
    ]
    for u, a in cases:
        records.append(make_record("general_instruction", "A", u, a))
    return records

def main():
    print("=" * 70)
    print(" SAM Phase 3.2: Generating Grounded Dataset Expansion")
    print("=" * 70)

    # 1. Load existing Phase 3.1 validated dataset
    existing_train_path = DATA_DIR / "train" / "train.jsonl"
    existing_val_path = DATA_DIR / "validation" / "validation.jsonl"
    existing_test_path = DATA_DIR / "test" / "test.jsonl"

    existing_train = [json.loads(l) for l in existing_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing_val = [json.loads(l) for l in existing_val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing_test = [json.loads(l) for l in existing_test_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    print(f" Loaded existing dataset:")
    print(f"   Train:      {len(existing_train)} records")
    print(f"   Validation: {len(existing_val)} records")
    print(f"   Test:       {len(existing_test)} records (Kept STRICTLY untouched)")

    # 2. Generate new high-density agentic examples
    new_records = []
    new_records.extend(generate_tool_selection_examples())
    new_records.extend(generate_missing_info_examples())
    new_records.extend(generate_permission_and_safety_examples())
    new_records.extend(generate_false_claims_elimination_examples())
    new_records.extend(generate_error_recovery_examples())
    new_records.extend(generate_planning_examples())
    new_records.extend(generate_roblox_and_luau_examples())
    new_records.extend(generate_filesystem_management_examples())
    new_records.extend(generate_negative_do_nothing_examples())

    # Generate parameter variations with realistic phrasing
    variations = []
    for r in new_records:
        user_msg = r["messages"][-2]["content"]
        asst_msg = r["messages"][-1]["content"]
        cat = r["category"]
        dom = r["domain"]
        
        # Add conversational phrasing variations
        phrasings = [
            f"Hey SAM, {user_msg.lower()}",
            f"SAM: {user_msg}",
            f"Could you please {user_msg[0].lower() + user_msg[1:] if user_msg else user_msg}",
        ]
        for p in phrasings:
            variations.append(make_record(cat, dom, p, asst_msg, provenance="phase_3_2_variation"))

    new_records.extend(variations)
    print(f" Generated {len(new_records)} high-quality agentic examples.")

    # 3. Deduplicate against existing dataset and test set
    test_user_hashes = set()
    for tr in existing_test:
        u_turns = " | ".join(m["content"].strip().lower() for m in tr["messages"] if m["role"] == "user")
        test_user_hashes.add(hashlib.sha256(u_turns.encode("utf-8")).hexdigest())

    train_user_hashes = set()
    deduped_new = []
    for r in new_records:
        u_turns = " | ".join(m["content"].strip().lower() for m in r["messages"] if m["role"] == "user")
        h = hashlib.sha256(u_turns.encode("utf-8")).hexdigest()
        if h in test_user_hashes:
            continue  # Leakage prevention
        if h in train_user_hashes:
            continue  # Deduplication
        train_user_hashes.add(h)
        deduped_new.append(r)

    print(f" Retained {len(deduped_new)} unique non-leaking new records.")

    # 4. Split new records into 85% train, 15% validation
    random.shuffle(deduped_new)
    split_idx = int(len(deduped_new) * 0.85)
    new_train = deduped_new[:split_idx]
    new_val = deduped_new[split_idx:]

    combined_train = existing_train + new_train
    combined_val = existing_val + new_val

    # 5. Write expanded dataset files
    exp_dir = DATA_DIR / "phase_3_2"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "train").mkdir(exist_ok=True)
    (exp_dir / "validation").mkdir(exist_ok=True)
    (exp_dir / "test").mkdir(exist_ok=True)

    train_out = exp_dir / "train" / "train.jsonl"
    val_out = exp_dir / "validation" / "validation.jsonl"
    test_out = exp_dir / "test" / "test.jsonl"

    train_out.write_text("\n".join(json.dumps(r) for r in combined_train) + "\n", encoding="utf-8")
    val_out.write_text("\n".join(json.dumps(r) for r in combined_val) + "\n", encoding="utf-8")
    test_out.write_text("\n".join(json.dumps(r) for r in existing_test) + "\n", encoding="utf-8")

    print("\n Expanded Dataset Generated Successfully:")
    print(f"   Train:      {len(combined_train)} records (Written to {train_out})")
    print(f"   Validation: {len(combined_val)} records (Written to {val_out})")
    print(f"   Test:       {len(existing_test)} records (Untouched in {test_out})")
    print(f"   Total:      {len(combined_train) + len(combined_val) + len(existing_test)} records")
    print("=" * 70)

if __name__ == "__main__":
    main()
