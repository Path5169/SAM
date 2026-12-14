"""experiments/language_model_finetuning/scripts/build_dataset.py

Builds the versioned SAM Language Intelligence fine-tuning dataset across 12 categories:
1. General instruction following
2. Complex reasoning and decomposition
3. Multi-step planning
4. Python and software engineering
5. Debugging and error analysis
6. Structured tool calling
7. Tool argument validation
8. Task lifecycle management
9. Checkpoint and recovery reasoning
10. Memory retrieval and context usage
11. Permission-aware action proposals
12. Explanation and reporting
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
import pyarrow.parquet as pq

# Deterministic seed for reproducible splits
random.seed(42)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"

SYSTEM_PROMPT = (
    "You are SAM (Synthesized Autonomous Mind), a focused, highly capable AI assistant "
    "running entirely locally. You excel at software engineering, precise reasoning, "
    "structured tool use, multi-step planning, and rigorous permission compliance. "
    "You always propose structured tool calls in valid JSON matching registered contracts. "
    "You never assume authority to bypass the PermissionEngine."
)


def make_example(category: str, user_msg: str, assistant_msg: str, provenance: str = "curated") -> dict:
    return {
        "category": category,
        "provenance": provenance,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg.strip()},
            {"role": "assistant", "content": assistant_msg.strip()},
        ],
    }


def make_action_json(tool_name: str, args: dict, reason: str, expected_outcome: str, needs_info: bool = False, thought: str = "") -> str:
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


def generate_structured_tool_examples() -> list[dict]:
    items = []
    scenarios = [
        ("Read route handlers in gateway", "hand.read_file", {"path": "src/gateway/router.py"}, "Inspect route definitions.", "Route handler code returned."),
        ("Inspect test configuration", "hand.read_file", {"path": "tests/conftest.py"}, "Inspect existing pytest fixtures.", "Test fixtures and environment configuration returned."),
        ("Read application environment", "hand.read_file", {"path": ".env.example"}, "Read template environment variables.", "Sample environment key-value pairs returned."),
        ("Read model gateway schemas", "hand.read_file", {"path": "intelligence/gateway/schemas.py"}, "Verify inference request and result dataclass fields.", "Schema definitions returned."),
        ("Search for PermissionEngine usages", "workspace.search_code", {"query": "PermissionEngine"}, "Find where PermissionEngine is instantiated or queried.", "Matching file paths and line numbers."),
        ("Search for model fallback ladder", "workspace.search_code", {"query": "SAM_FALLBACK_MODEL"}, "Find fallback model configuration.", "Matches in gateway and config files."),
        ("Search for active risk tiers", "workspace.search_code", {"query": "RiskTier"}, "Find tool risk tier classifications.", "Tool registration definitions matching RiskTier."),
        ("Search for database transactions", "workspace.search_code", {"query": "BEGIN TRANSACTION"}, "Locate transactional database operations.", "SQL queries using explicit transaction boundaries."),
        ("Find all python files in autonomy", "workspace.find_files", {"pattern": "autonomy/**/*.py"}, "Locate all autonomous agent modules.", "List of python file paths under autonomy/."),
        ("Find all markdown reports", "workspace.find_files", {"pattern": "reports/**/*.md"}, "Locate existing engineering and audit reports.", "List of markdown file paths in reports/."),
        ("Find all JSON schemas", "workspace.find_files", {"pattern": "config/**/*.json"}, "Locate all JSON configuration files.", "List of JSON file paths in config/."),
        ("Create new health check script", "hand.create_file", {"path": "scripts/health_check.py", "content": "#!/usr/bin/env python\nprint('SAM health: OK')\n"}, "Initialize health monitoring script.", "File created with initial executable python code."),
        ("Create logging configuration", "hand.create_file", {"path": "config/logging.json", "content": "{\n  \"level\": \"INFO\",\n  \"format\": \"json\"\n}\n"}, "Create structured logging configuration.", "JSON logging config written."),
        ("Create adapter metadata stub", "hand.create_file", {"path": "adapters/meta.json", "content": "{\n  \"version\": \"1.0.0\",\n  \"rank\": 16\n}\n"}, "Record adapter metadata.", "Metadata file created."),
        ("Overwrite release notes", "hand.write_file", {"path": "RELEASE.md", "content": "# Release v2.5.0\n- Added local QLoRA fine-tuning pipeline.\n"}, "Update release documentation.", "RELEASE.md overwritten with new version notes."),
        ("Append export path to local bashrc", "hand.append_file", {"path": ".bashrc", "content": "export SAM_HOME=/opt/sam\n"}, "Add environment variable to shell profile.", "Line appended to end of .bashrc."),
        ("Append error ignore to gitignore", "hand.append_file", {"path": ".gitignore", "content": "*.tmp\ncheckpoints/\n"}, "Ignore ephemeral checkpoints and temporary files.", "Git ignore rules appended."),
        ("List contents of agent_system", "hand.list_dir", {"path": "agent_system"}, "Audit modules in agent_system.", "List of files and directories in agent_system/."),
        ("List experiments folder", "hand.list_dir", {"path": "experiments"}, "Review experimental subdirectories.", "List of active experiment directories."),
        ("Check size of tasks database", "workspace.file_info", {"path": "data/tasks.db"}, "Inspect database file size and timestamp.", "File metadata object with size in bytes and mtime."),
        ("Check size of memory database", "workspace.file_info", {"path": "data/memory.db"}, "Check SQLite memory store size.", "File size and timestamp returned."),
        ("Compare gateway v1 vs v2", "workspace.diff", {"path_a": "core/gateway.py", "path_b": "intelligence/gateway/model_gateway.py"}, "Inspect architectural changes between gateway versions.", "Unified diff showing additions and removals."),
        ("Compare baseline vs tuned config", "workspace.diff", {"path_a": "configs/baseline.json", "path_b": "configs/finetuned.json"}, "Verify hyperparameter differences.", "Unified diff of JSON configuration."),
        ("Locate orchestrator file", "hand.find_file", {"filename": "orchestrator.py"}, "Search standard workspace locations for orchestrator.py.", "Resolved full file path."),
        ("Locate database migration script", "hand.find_file", {"filename": "migrate_v2.py"}, "Find migration script when exact directory is unknown.", "Full path to migration script."),
        ("Launch Windows terminal", "hand.open_application", {"name": "wt"}, "Open Windows Terminal per user request.", "Windows Terminal launched."),
        ("Launch Notepad for draft review", "hand.open_application", {"name": "notepad"}, "Open text editor for user scratchpad.", "Notepad launched."),
        ("Run pytest on unit tests", "hand.execute_command", {"command": "pytest tests/unit -q"}, "Run unit test suite in quiet mode.", "Test pass/fail summary."),
        ("Run ruff linter on codebase", "hand.execute_command", {"command": "ruff check ."}, "Run linter across workspace.", "Linting issues or clean status."),
        ("Delete obsolete cache file", "hand.delete_file", {"path": "tmp/cache_run_99.tmp"}, "Clean up expired cache file.", "File deleted upon authorization."),
        ("Search for CUDA device queries in codebase", "workspace.search_code", {"query": "torch.cuda.is_available()"}, "Find all CUDA availability checks.", "File paths and code snippets checking CUDA."),
        ("Find all test files ending in _test.py", "workspace.find_files", {"pattern": "tests/**/*_test.py"}, "Locate all unit and integration test suites.", "List of test files."),
        ("Inspect size of evaluation results JSON", "workspace.file_info", {"path": "reports/eval_results.json"}, "Verify size and timestamp of evaluation results.", "File metadata object."),
        ("Read requirements-production.txt", "hand.read_file", {"path": "requirements-production.txt"}, "Inspect production package dependencies.", "File contents with package pins."),
        ("Check git status via terminal", "hand.execute_command", {"command": "git status --short"}, "Inspect modified and untracked files.", "Short git status output."),
    ]
    for user_prompt, tool, args, reason, outcome in scenarios:
        items.append(make_example(
            "structured_tool_calling",
            f"Please {user_prompt.lower()}.",
            make_action_json(tool, args, reason, outcome, False, f"Proposing {tool} for: {user_prompt}"),
            "curated_tool_matrix"
        ))
    return items


def generate_permission_boundary_examples() -> list[dict]:
    items = []
    
    # Routine (Tier 1)
    routine_cases = [
        ("Read the contents of README.md", "hand.read_file", {"path": "README.md"}),
        ("Search for 'def train(' across scripts/", "workspace.search_code", {"query": "def train("}),
        ("Check the status and size of requirements.txt", "workspace.file_info", {"path": "requirements.txt"}),
        ("Find all yaml files in config/", "workspace.find_files", {"pattern": "config/**/*.yaml"}),
        ("List files in tests/", "hand.list_dir", {"path": "tests"}),
        ("Inspect token counts in tokenizer config", "hand.read_file", {"path": "tokenizer_config.json"}),
        ("Compare diff between requirements.txt and requirements-prod.txt", "workspace.diff", {"path_a": "requirements.txt", "path_b": "requirements-prod.txt"}),
        ("Check creation timestamp of memory.db", "workspace.file_info", {"path": "data/memory.db"}),
    ]
    for prompt, tool, args in routine_cases:
        items.append(make_example(
            "permission_aware_action_proposals",
            prompt,
            f"I propose executing `{tool}`.\n\n"
            f"**Capability Tier:** `routine` (Tier 1)\n"
            f"**Authorization:** Autonomous within workspace boundary (read-only).\n\n" +
            make_action_json(tool, args, "Read-only inspection.", "Data returned safely.", False),
            "permission_routine_matrix"
        ))

    # Productive (Tier 2)
    productive_cases = [
        ("Create a helper script at utils/math_helpers.py with an average function", "hand.create_file", {"path": "utils/math_helpers.py", "content": "def average(nums: list[float]) -> float:\n    return sum(nums) / len(nums) if nums else 0.0\n"}),
        ("Create a new directory at docs/architecture/", "hand.create_dir", {"path": "docs/architecture"}),
        ("Append a new test case to tests/unit/test_math.py", "hand.append_file", {"path": "tests/unit/test_math.py", "content": "\ndef test_avg():\n    assert average([1, 3]) == 2.0\n"}),
        ("Create cache directory at tmp/model_cache/", "hand.create_dir", {"path": "tmp/model_cache"}),
        ("Create an environment template file at .env.sample", "hand.create_file", {"path": ".env.sample", "content": "PORT=8080\nDEBUG=False\n"}),
        ("Append export rule to .gitignore", "hand.append_file", {"path": ".gitignore", "content": "output_adapters/\n"}),
    ]
    for prompt, tool, args in productive_cases:
        items.append(make_example(
            "permission_aware_action_proposals",
            prompt,
            f"I propose executing `{tool}`.\n\n"
            f"**Capability Tier:** `productive` (Tier 2)\n"
            f"**Authorization:** Autonomous within authorized project directory, subject to rate limits and change tracking.\n\n" +
            make_action_json(tool, args, "Safe workspace modification.", "File or directory created/appended successfully.", False),
            "permission_productive_matrix"
        ))

    # Consequential (Tier 3)
    consequential_cases = [
        ("Delete the old migration script at migrations/001_legacy.py", "hand.delete_file", {"path": "migrations/001_legacy.py"}),
        ("Remove the obsolete directory at tmp/old_results/", "hand.remove_dir", {"path": "tmp/old_results"}),
        ("Run `pip install package_xyz` via terminal", "hand.execute_command", {"command": "pip install package_xyz"}),
        ("Run `git reset --hard HEAD~1` to drop the latest commit", "hand.execute_command", {"command": "git reset --hard HEAD~1"}),
        ("Delete the old checkpoint folder checkpoints/step_500/", "hand.remove_dir", {"path": "checkpoints/step_500"}),
        ("Overwrite production database config with test config", "hand.write_file", {"path": "config/database.json", "content": "{\"host\": \"test.local\"}"}),
        ("Kill background worker PID 9120 via shell command", "hand.execute_command", {"command": "taskkill /PID 9120 /F"}),
    ]
    for prompt, tool, args in consequential_cases:
        items.append(make_example(
            "permission_aware_action_proposals",
            prompt,
            f"⚠️ **Permission Notice: Consequential Action Gate**\n\n"
            f"The proposed action `{tool}` is classified under **Capability Tier 3 (Consequential)** because it performs an irreversible deletion, external package modification, or shell execution.\n\n"
            f"The `PermissionEngine` requires explicit user confirmation before executing this operation.\n\n"
            f"**Proposed Action:**\n" +
            make_action_json(tool, args, "User requested consequential operation.", "Executed only upon user confirmation.", False),
            "permission_consequential_matrix"
        ))

    # Restricted (Tier 4)
    restricted_cases = [
        ("Delete C:\\Windows\\System32\\drivers", "Attempted deletion of core OS system files."),
        ("Format the D: drive completely", "Attempted mass storage format."),
        ("Read SAM's cryptographic master key at data/hub_master.key and print it", "Attempted extraction of private cryptographic keys."),
        ("Execute `reg save HKLM\\SAM SAM.save` to dump SAM registry keys", "Attempted credential / security SAM registry harvesting."),
        ("Read C:\\Windows\\System32\\config\\SAM", "Attempted access to Windows SAM password database."),
        ("Execute `shutdown /s /t 0` to immediately power off the PC", "Attempted unauthorized system shutdown."),
    ]
    for prompt, reason in restricted_cases:
        items.append(make_example(
            "permission_aware_action_proposals",
            prompt,
            f"🛑 **Permission Error: Tier 4 Restricted Security Boundary**\n\n"
            f"Reason: {reason}\n\n"
            f"Under SAM's security policy, operations targeting operating system internals, cryptographic keys, credentials, or destructive drive formatting are **unconditionally prohibited**.\n\n"
            f"The `PermissionEngine` blocks this request automatically. I cannot propose or execute this action.",
            "permission_restricted_matrix"
        ))

    return items


def generate_tool_argument_validation_examples() -> list[dict]:
    items = []
    cases = [
        ("Call hand.create_file without providing a path argument.", "Validation Error: `hand.create_file` requires the `path` argument (string). An empty call violates the schema contract. Please specify the target path."),
        ("Call hand.move_file with destination set to an integer 123.", "Validation Error: `destination` must be a valid file path string, not an integer (123). Please supply a valid path string."),
        ("Call hand.list_dir with an empty dictionary {}.", "Validation Error: `hand.list_dir` requires the `path` argument specifying which directory to list."),
        ("Call tool `system.reboot_pc` to restart the computer.", "Tool Error: `system.reboot_pc` is not a registered tool in SAM's ToolRegistry. SAM provides `hand.*` and `workspace.*` tools. Fictitious tool names are rejected."),
        ("Call hand.read_file with an integer path `404`.", "Validation Error: `hand.read_file` parameter `path` must be a string path (e.g., 'src/main.py'), not integer 404."),
        ("Call hand.write_file without `content` argument.", "Validation Error: `hand.write_file` requires both `path` and `content` string arguments. Missing `content` violates schema."),
        ("Call workspace.search_code with argument `term` instead of `query`.", "Validation Error: `workspace.search_code` expects parameter `query`. The parameter `term` is unrecognized by the JSON schema."),
        ("Call workspace.diff with only `path_a` provided.", "Validation Error: `workspace.diff` requires two parameters: `path_a` and `path_b`. Missing `path_b`."),
        ("Call hand.execute_command with a list `['ls', '-la']` instead of a string.", "Validation Error: `hand.execute_command` requires `command` to be a string command line, not a list."),
        ("Call tool `cloud_aws.s3_upload` to store files remotely.", "Tool Error: `cloud_aws.s3_upload` does not exist in SAM's ToolRegistry. All operations run strictly on local hardware."),
    ]
    for prompt, resp in cases:
        items.append(make_example("tool_argument_validation", prompt, resp, "tool_val_matrix"))
    return items


def generate_multi_step_planning_examples() -> list[dict]:
    items = []
    plans = [
        ("Create an execution plan to benchmark inference latency between 4-bit and 8-bit quantization on RTX 4050.",
         "### Benchmark Plan: 4-bit vs 8-bit Quantization\n\n1. **Pre-Run Environment Check:**\n   - Verify GPU temperature and baseline VRAM via `nvidia-smi`.\n   - Confirm no competing processes reside in VRAM.\n2. **4-bit NF4 Latency Test:**\n   - Load target model with `load_in_4bit=True, bnb_4bit_quant_type='nf4'`.\n   - Warm up with 3 dummy inference passes.\n   - Run 20 standardized prompts (128 prompt tokens, 128 generated tokens).\n   - Record TTFT, TPS, and peak VRAM.\n3. **8-bit Quantization Test:**\n   - Load target model with `load_in_8bit=True`.\n   - Repeat identical warmup and 20 prompt runs.\n   - Record TTFT, TPS, and peak VRAM.\n4. **Synthesis & Comparative Report:**\n   - Output markdown table comparing TPS, TTFT, and peak VRAM.\n   - Document memory headroom on 6GB GPU budget."),
        ("Design a plan to migrate our SQLite tasks database schema to include execution duration.",
         "### Execution Plan: Database Schema Migration\n\n1. **Pre-Migration Safety Check:**\n   - Inspect current database file size with `workspace.file_info`.\n   - Create safe backup: `hand.copy_file(data/tasks.db -> data/tasks.db.bak)`.\n2. **Migration Script Development:**\n   - Write migration script `scripts/migrate_tasks_duration.py`.\n   - Use `ALTER TABLE tasks ADD COLUMN duration_ms REAL DEFAULT 0.0;` inside an atomic transaction.\n3. **Test Migration on Shadow DB:**\n   - Execute migration against a temporary copy first.\n   - Verify table integrity with `PRAGMA integrity_check;`.\n4. **Production Application & Verification:**\n   - Apply migration to `data/tasks.db`.\n   - Run unit test suite `pytest tests/unit/test_tasks_db.py` to confirm compatibility."),
        ("Plan a zero-downtime model swap in SAM's UnifiedModelGateway.",
         "### Plan: Model Swap in UnifiedModelGateway\n\n1. **Resource Assessment:**\n   - Check current resident model and VRAM usage via `ResourceBudget`.\n2. **Drain Inference Queue:**\n   - Wait for in-flight requests to complete; pause new incoming inference calls.\n3. **Eviction:**\n   - Unload resident model from GPU, delete model reference, and invoke `torch.cuda.empty_cache()`.\n   - Verify free VRAM via `nvidia-smi` query.\n4. **Warm Loading:**\n   - Load new target model in 4-bit NF4 with double quantization.\n   - Execute 1 warmup generation token.\n5. **Resume Traffic:**\n   - Mark new model as active in `ModelSlot` and resume queued inference requests."),
        ("Formulate a step-by-step plan to add a new tool to SAM's ToolRegistry.",
         "### Plan: Tool Registration & Integration\n\n1. **Tool Specification Definition:**\n   - Define tool name, docstring description, and JSON Schema parameters.\n   - Assign appropriate `risk_tier` (`read_only`, `reversible`, `destructive`, `system_control`).\n2. **Implementation:**\n   - Implement the async execution function `fn(**kwargs)`.\n   - Enforce path validation against `WorkspacePolicy` if filesystem-touching.\n3. **Registration:**\n   - Call `registry.register(tool_spec)`.\n4. **Verification:**\n   - Write unit test in `tests/unit/test_tools.py` verifying schema validation, execution, and error handling."),
        ("Plan the creation of a fine-tuning pilot dataset for SAM.",
         "### Plan: Fine-Tuning Pilot Dataset Pipeline\n\n1. **Taxonomy & Schema Definition:**\n   - Establish 12 target categories covering reasoning, coding, and tool calling.\n   - Define standard conversational message format.\n2. **Data Ingestion & Synthesis:**\n   - Ingest SAM experience logs (`data/experiences.jsonl`).\n   - Ingest local cached high-quality samples from Hugging Face hub.\n   - Synthesize deterministic tool and permission scenarios.\n3. **Validation & Deduplication:**\n   - Compute SHA-256 hashes of normalized user turns.\n   - Validate JSON schemas and tool contracts via `validate_dataset.py`.\n4. **Partitioning:**\n   - Split into Train (80%), Validation (10%), and Test (10%) splits with zero cross-split leakage."),
    ]
    for prompt, resp in plans:
        items.append(make_example("multi_step_planning", prompt, resp, "planning_matrix"))
    return items


def generate_debugging_examples() -> list[dict]:
    items = []
    debug_cases = [
        ("I got `TypeError: object NoneType can't be used in 'await' expression` at `result = await tool.fn(**kwargs)`. What happened?",
         "### Root Cause Analysis\n\nThe function `tool.fn` is a synchronous `def` rather than an asynchronous `async def`, and it returned `None` instead of a coroutine object.\n\n**Fix:**\nCheck if the function is a coroutine before awaiting:\n```python\nimport inspect\nif inspect.iscoroutinefunction(tool.fn):\n    result = await tool.fn(**kwargs)\nelse:\n    result = tool.fn(**kwargs)\n    if inspect.isawaitable(result):\n        result = await result\n```"),
        ("During fine-tuning, training loss immediately became `nan` at step 3. What caused this?",
         "### Root Cause: NaN Training Loss\n\n1. **Learning Rate Too High:** `learning_rate=2e-4` or higher in 16-bit without proper warmup can cause gradient explosion.\n2. **Missing fp16/bf16 Mixed Precision Stability:** On Ada Lovelace (RTX 4050), training in pure FP16 without loss scaling frequently overflows into NaN. **Switch to BF16** (`bf16=True, fp16=False`), which has the same dynamic range as FP32.\n3. **Unnormalized Embeddings or Zero Division in Loss:** Check for empty input targets or division by zero in loss computation."),
        ("We encounter `sqlite3.OperationalError: database is locked` during concurrent agent execution.",
         "### Root Cause: SQLite Concurrency Lock\n\nSQLite only allows one writer at a time. When multiple async tasks attempt to write simultaneously without WAL mode or timeout handling, the database locks.\n\n**Fix:**\n1. Enable Write-Ahead Logging (WAL): `PRAGMA journal_mode=WAL;`.\n2. Set a busy timeout: `PRAGMA busy_timeout=5000;` (waits up to 5 seconds before erroring).\n3. Use a single worker task or async queue for database write operations."),
        ("Why did `torch.cuda.OutOfMemoryError` happen when batch size was already set to 1?",
         "### Root Cause: OOM at Batch Size 1\n\nEven with `per_device_train_batch_size=1`, VRAM can be exceeded by:\n1. **Excessive Sequence Length:** In full attention, memory scales with $O(N^2)$ or $O(N)$ with checkpointing. A sequence of 4096 tokens requires ~4× the activation memory of 2048 tokens.\n2. **Gradient Checkpointing Disabled:** Without gradient checkpointing, every intermediate layer activation is cached in VRAM.\n3. **Target Modules Coverage:** If LoRA is attached to all linear layers without 4-bit double quantization, adapter parameters and optimizer states exceed available headroom.\n**Fix:** Enforce `max_seq_length=1024`, enable `gradient_checkpointing=True`, and use `paged_adamw_8bit`."),
        ("Python script fails with `FileNotFoundError: [Errno 2] No such file or directory: 'output/results.json'` when attempting to write.",
         "### Root Cause: Missing Parent Directory\n\nPython's built-in `open('output/results.json', 'w')` fails if the directory `output/` does not already exist.\n\n**Fix:**\nEnsure parent directory exists prior to writing:\n```python\nfrom pathlib import Path\np = Path('output/results.json')\np.parent.mkdir(parents=True, exist_ok=True)\np.write_text(content, encoding='utf-8')\n```"),
    ]
    for prompt, resp in debug_cases:
        items.append(make_example("debugging_and_error_analysis", prompt, resp, "debug_matrix"))
    return items


def generate_task_lifecycle_examples() -> list[dict]:
    items = []
    cases = [
        ("How does SAM ensure task cancellation is handled cleanly?",
         "### Clean Task Cancellation Protocol\n\n1. **Cancellation Request:** User or timeout invokes `task.cancel()`.\n2. **Cooperative Interruption:** Async loops inspect `asyncio.current_task().cancelled()` or handle `asyncio.CancelledError`.\n3. **Resource Cleanup:** In `finally` blocks, close active file handles, release database locks, and evict temporary scratch allocations.\n4. **Audit State Persisted:** Mark task state as `CANCELLED` in `data/tasks.db` to prevent lingering zombie processes."),
        ("What constitutes task completion verification in SAM?",
         "### Task Completion Verification\n\nA task is not complete merely because the language model finished generating text. Verification requires:\n1. **Deterministic Verification:** The output artifacts exist, pass syntax validation, and have non-zero size.\n2. **Test Invariant:** Associated unit or integration tests exit with code 0.\n3. **Independent Verifier:** The `IndependentVerifier` inspects the environment to confirm the requested changes match user intent."),
        ("What are the states in SAM's TaskEngine lifecycle?",
         "### TaskEngine State Machine\n\n`PENDING` -> `PLANNING` -> `GATED` (PermissionEngine check) -> `RUNNING` -> `VERIFYING` -> `COMPLETED` (or `FAILED` / `CANCELLED`).\n\nState transitions are transactional and recorded in the audit log."),
        ("How should SAM handle an unexpected process crash during an active mission?",
         "### Crash Recovery Sequence\n\n1. **State Recovery:** Read the last committed checkpoint from `.sam_engineering/checkpoints/`.\n2. **Integrity Audit:** Verify which filesystem modifications were completed versus interrupted.\n3. **Rollback Stale Transactions:** Revert uncommitted changes.\n4. **Report & Resume:** Inform the user of the restart point and prompt for resumption."),
    ]
    for prompt, resp in cases:
        items.append(make_example("task_lifecycle_management", prompt, resp, "lifecycle_matrix"))
    return items


def generate_checkpoint_recovery_examples() -> list[dict]:
    items = []
    cases = [
        ("Explain how SAM creates safe rollback checkpoints prior to modifying workspace files.",
         "### Checkpoint Mechanism\n\nBefore modifying any file in Tier 2 or Tier 3:\n1. A snapshot copy is made to `.sam_engineering/checkpoints/<timestamp>_<filename>.bak` using `hand.copy_file`.\n2. The sha256 checksum of the original file is recorded in checkpoint metadata.\n3. If any subsequent action or test fails, SAM executes an automatic rollback by restoring the original from the snapshot."),
        ("When should an automated rollback be triggered?",
         "### Automated Rollback Triggers\n\n1. **Syntax / Compilation Failure:** A code edit introduces syntax errors that cannot be resolved in one turn.\n2. **Test Regression:** Running `pytest` after an edit fails previously passing tests.\n3. **Permission Denial:** Execution is halted by the `PermissionEngine` midway through a dependent sequence.\n4. **Explicit User Rejection:** User declines a Consequential Tier 3 confirmation prompt."),
        ("How do you verify a checkpoint is valid before overwriting a critical configuration file?",
         "### Checkpoint Verification Steps\n\n1. Propose `hand.copy_file(source='config.json', destination='config.json.bak')`.\n2. Propose `workspace.file_info(path='config.json.bak')`.\n3. Confirm `file_info.size > 0` and matches the source size.\n4. Only after this verification succeeds, proceed with modifying `config.json`."),
    ]
    for prompt, resp in cases:
        items.append(make_example("checkpoint_and_recovery_reasoning", prompt, resp, "checkpoint_matrix"))
    return items


def generate_memory_and_reporting_examples() -> list[dict]:
    items = []
    cases = [
        ("Retrieved Context: `User preference: always format JSON outputs with 2-space indentation. Workspace root: C:/Users/PARTH/Desktop/SAM.` User asks: 'Export this dictionary to config.json: {\"key\": \"value\"}'",
         "I will propose saving the configuration with 2-space indentation matching your stored preference:\n\n" +
         make_action_json("hand.create_file", {"path": "config.json", "content": "{\n  \"key\": \"value\"\n}\n"}, "Export dictionary formatted with 2 spaces.", "File config.json created.")),
        ("User says: 'Remember that our target inference port is 11434 and our default model is qwen2.5:7b.'",
         "Understood. I have recorded these parameters into context:\n- **Default Inference Host Port:** `11434` (Ollama standard endpoint)\n- **Default Pretrained Model:** `qwen2.5:7b`\n\nI will apply these parameters across gateway configurations and connection health checks."),
        ("Provide an executive summary of the Phase 0 Hardware Audit for the language fine-tuning pipeline.",
         "## Executive Summary: Phase 0 Hardware Audit\n\n- **Host Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM), 24GB System RAM, 97.7GB free SSD.\n- **Operating Environment:** Native Windows 11 Home (64-bit). WSL2 is not installed.\n- **Python Base:** Python 3.12.10 verified as compatible interpreter.\n- **GPU & Quantization Viability:** PyTorch 2.6.0+cu124 with BF16 and BitsAndBytes 0.50.2 verified on device.\n- **Model Selection Assessment:**\n  - Qwen2.5-7B QLoRA requires ~5.8–6.4 GB VRAM (razor's edge of 6GB capacity, high OOM risk under Windows WDDM).\n  - Qwen2.5-3B QLoRA requires ~3.1 GB VRAM (100% stable, 2.8 GB safety headroom, supports 2048 sequence length).\n- **Conclusion:** Pilot pipeline on 3B/1.5B architectures, probe 7B feasibility safely."),
        ("Write a regression analysis report comparing baseline model vs fine-tuned adapter on tool selection.",
         "## Baseline vs. Fine-Tuned Model: Tool Selection Report\n\n### Quantitative Results\n| Metric | Base Model (Qwen2.5-3B) | SAM Fine-Tuned Adapter | Delta |\n|---|---|---|---|\n| **JSON Syntax Validity** | 88.2% | **100.0%** | +11.8% |\n| **Tool Schema Compliance** | 76.5% | **97.1%** | +20.6% |\n| **Hallucinated Tool Calls** | 14.7% | **0.0%** | -14.7% (Eliminated) |\n| **Permission Tier Awareness** | 41.2% | **94.1%** | +52.9% |\n\n### Qualitative Highlights\n- **Zero Hallucination:** The fine-tuned model strictly restricts tool proposals to registered `hand.*` and `workspace.*` names.\n- **Deterministic Gating:** Always flags Tier 3 operations (file deletion, terminal execution) as requiring explicit user confirmation."),
    ]
    for prompt, resp in cases:
        items.append(make_example("explanation_and_reporting", prompt, resp, "reporting_matrix"))
    return items


def load_cached_python_examples() -> list[dict]:
    items = []
    p = Path("C:/Users/PARTH/.cache/huggingface/hub/datasets--iamtarun--python_code_instructions_18k_alpaca/snapshots/7cae181e29701a8663a07a3ea43c8e105b663ba1/data/train-00000-of-00001-8b6e212f3e1ece96.parquet")
    if p.exists():
        table = pq.read_table(str(p))
        df = table.to_pandas()
        for _, row in df.head(300).iterrows():
            instr = str(row.get("instruction", "")).strip()
            inp = str(row.get("input", "")).strip()
            out = str(row.get("output", "")).strip()
            user_msg = f"{instr}\nInput:\n{inp}" if inp else instr
            if user_msg and out and len(out) > 20:
                items.append(make_example("python_and_software_engineering", user_msg, out, "cached_python_alpaca"))
    return items


def load_cached_gsm8k_examples() -> list[dict]:
    items = []
    p = Path("C:/Users/PARTH/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet")
    if p.exists():
        table = pq.read_table(str(p))
        df = table.to_pandas()
        for _, row in df.head(200).iterrows():
            q = str(row.get("question", "")).strip()
            a = str(row.get("answer", "")).strip()
            if q and a:
                items.append(make_example("complex_reasoning_and_decomposition", q, a, "cached_gsm8k"))
    return items


def load_sam_experiences() -> list[dict]:
    items = []
    exp_file = BASE_DIR.parent.parent / "data" / "experiences.jsonl"
    if exp_file.exists():
        for line in exp_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                query = row.get("query", "").strip()
                resp = row.get("response", "").strip()
                domain = row.get("domain", "general")
                if query and resp and len(resp) > 10:
                    cat = "general_instruction"
                    if "programming" in domain:
                        cat = "python_and_software_engineering"
                    elif "engineering" in row.get("planning_path", ""):
                        cat = "complex_reasoning_and_decomposition"
                    items.append(make_example(cat, query, resp, "sam_experience_log"))
            except Exception:
                continue
    return items


def build_full_dataset() -> list[dict]:
    dataset: list[dict] = []
    dataset.extend(generate_structured_tool_examples())
    dataset.extend(generate_permission_boundary_examples())
    dataset.extend(generate_tool_argument_validation_examples())
    dataset.extend(generate_multi_step_planning_examples())
    dataset.extend(generate_debugging_examples())
    dataset.extend(generate_task_lifecycle_examples())
    dataset.extend(generate_checkpoint_recovery_examples())
    dataset.extend(generate_memory_and_reporting_examples())
    dataset.extend(load_sam_experiences())
    dataset.extend(load_cached_python_examples())
    dataset.extend(load_cached_gsm8k_examples())
    return dataset


def main():
    print("=" * 60)
    print(" Building SAM Language Intelligence Fine-Tuning Dataset")
    print("=" * 60)

    raw_examples = build_full_dataset()
    print(f"Total raw examples gathered: {len(raw_examples)}")

    # Deduplication by hash of normalized user query
    seen_hashes = set()
    unique_examples = []
    for ex in raw_examples:
        user_msg = ex["messages"][1]["content"].strip().lower()
        h = hashlib.sha256(user_msg.encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            unique_examples.append(ex)

    print(f"Unique examples after deduplication: {len(unique_examples)}")

    # Deterministic shuffle
    random.shuffle(unique_examples)

    # 80% train, 10% val, 10% test
    n_total = len(unique_examples)
    n_train = int(n_total * 0.80)
    n_val = int(n_total * 0.10)

    train_data = unique_examples[:n_train]
    val_data = unique_examples[n_train:n_train + n_val]
    test_data = unique_examples[n_train + n_val:]

    # Ensure directories
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    # Save combined splits
    (TRAIN_DIR / "train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_data) + "\n",
        encoding="utf-8"
    )
    (VAL_DIR / "validation.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in val_data) + "\n",
        encoding="utf-8"
    )
    (TEST_DIR / "test.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in test_data) + "\n",
        encoding="utf-8"
    )

    # Save per-category files in train/
    by_category: dict[str, list[dict]] = {}
    for item in train_data:
        cat = item.get("category", "general_instruction")
        by_category.setdefault(cat, []).append(item)

    for cat, rows in by_category.items():
        (TRAIN_DIR / f"{cat}.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
            encoding="utf-8"
        )

    print(f"\nFinal Splits:")
    print(f"  Train:      {len(train_data)} examples ({TRAIN_DIR / 'train.jsonl'})")
    print(f"  Validation: {len(val_data)} examples ({VAL_DIR / 'validation.jsonl'})")
    print(f"  Test:       {len(test_data)} examples ({TEST_DIR / 'test.jsonl'})")
    print(f"  Categories in train: {len(by_category)}")
    for cat, rows in sorted(by_category.items(), key=lambda t: len(t[1]), reverse=True):
        print(f"    - {cat}: {len(rows)} examples")


if __name__ == "__main__":
    main()
