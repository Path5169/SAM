import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from application.composition.paths import install_import_paths
install_import_paths()

import json, os, glob, hashlib, collections
from agent_system.registry import ToolRegistry
from agent_system.hand_tools import register_hand_tools
from agent_system.workspace_tools import register_workspace_tools
from actuation.core.actuation_core import ActuationCore

data_dir = "experiments/language_model_finetuning/data/phase_3_2"
train_path = os.path.join(data_dir, "train", "train.jsonl")
val_path = os.path.join(data_dir, "validation", "validation.jsonl")
test_path = os.path.join(data_dir, "test", "test.jsonl")

def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                records.append(data)
            except Exception as e:
                print(f"Error reading {path} line {idx}: {e}")
    return records

train_data = load_jsonl(train_path)
val_data = load_jsonl(val_path)
test_data = load_jsonl(test_path)

print(f"Counts: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}, Total={len(train_data)+len(val_data)+len(test_data)}")

# Extract prompt text
def get_user_prompt(record):
    if "messages" in record:
        for m in record["messages"]:
            if m.get("role") == "user":
                return m.get("content", "").strip()
    return record.get("prompt", record.get("input", "")).strip()

train_prompts = [get_user_prompt(r) for r in train_data]
val_prompts = [get_user_prompt(r) for r in val_data]
test_prompts = [get_user_prompt(r) for r in test_data]

train_prompt_set = set(train_prompts)
val_prompt_set = set(val_prompts)
test_prompt_set = set(test_prompts)

train_test_overlap = train_prompt_set.intersection(test_prompt_set)
train_val_overlap = train_prompt_set.intersection(val_prompt_set)
val_test_overlap = val_prompt_set.intersection(test_prompt_set)

print(f"Exact Overlap: Train-Test={len(train_test_overlap)}, Train-Val={len(train_val_overlap)}, Val-Test={len(val_test_overlap)}")

# Duplicates within splits
train_dups = len(train_prompts) - len(train_prompt_set)
val_dups = len(val_prompts) - len(val_prompt_set)
test_dups = len(test_prompts) - len(test_prompt_set)
print(f"Internal duplicate prompts: Train={train_dups}, Val={val_dups}, Test={test_dups}")

# Inspect Tool Registry tools
from agent_system.workspace_policy import WorkspacePolicy
policy = WorkspacePolicy(allowed_roots=[Path(".")])
registry = ToolRegistry()
core = ActuationCore()
register_hand_tools(registry, core, workspace_policy=policy)
register_workspace_tools(registry, workspace_policy=policy)
registered_tools = {s.name: s for s in registry.all()}
print(f"Total Registered Tools in SAM: {len(registered_tools)}")
print("Registered Tool Names:", sorted(list(registered_tools.keys())))

# Categories
def get_category(record):
    return record.get("category", record.get("meta", {}).get("category", "unclassified"))

train_cats = collections.Counter([get_category(r) for r in train_data])
val_cats = collections.Counter([get_category(r) for r in val_data])
test_cats = collections.Counter([get_category(r) for r in test_data])
print("Train categories:", train_cats)
print("Val categories:", val_cats)
print("Test categories:", test_cats)

# Extract tool calls from assistant responses
def extract_tool_calls(record):
    tools_found = []
    text = ""
    if "messages" in record:
        for m in record["messages"]:
            if m.get("role") == "assistant":
                text += m.get("content", "") + " "
    else:
        text = record.get("response", record.get("output", ""))
    
    # Check JSON tool blocks
    import re
    # matches {"tool": "...", "args": {...}} or {"tool_name": "...", "arguments": {...}}
    pattern = re.compile(r'\{[^{}]*"(?:tool|tool_name|action)"\s*:\s*"([^"]+)"[^{}]*\}')
    matches = pattern.findall(text)
    for m in matches:
        tools_found.append(m)
    return tools_found

all_extracted_tools = collections.Counter()
for r in train_data + val_data + test_data:
    for t in extract_tool_calls(r):
        all_extracted_tools[t] += 1

print("Extracted tool calls count:", all_extracted_tools)
unregistered = [t for t in all_extracted_tools if t not in registered_tools]
print("Unregistered tools found in dataset tool calls:", unregistered)
