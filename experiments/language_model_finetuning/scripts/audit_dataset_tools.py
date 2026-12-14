import sys, json, re, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from application.composition.paths import install_import_paths
install_import_paths()

from agent_system.registry import ToolRegistry
from agent_system.hand_tools import register_hand_tools
from agent_system.workspace_tools import register_workspace_tools
from agent_system.workspace_policy import WorkspacePolicy
from actuation.core.actuation_core import ActuationCore

policy = WorkspacePolicy(allowed_roots=[Path(".")])
registry = ToolRegistry()
core = ActuationCore()
register_hand_tools(registry, core, workspace_policy=policy)
register_workspace_tools(registry, workspace_policy=policy)
registered_tools = {s.name: s for s in registry.all()}

data_dir = "experiments/language_model_finetuning/data/phase_3_2"
train_path = Path(data_dir) / "train" / "train.jsonl"
val_path = Path(data_dir) / "validation" / "validation.jsonl"
test_path = Path(data_dir) / "test" / "test.jsonl"

def load_jsonl(p):
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

train_records = load_jsonl(train_path)
val_records = load_jsonl(val_path)
test_records = load_jsonl(test_path)
all_records = train_records + val_records + test_records

tool_call_counts = collections.Counter()
tool_arg_errors = []
unregistered_tools = collections.Counter()
valid_tool_calls = 0

for split_name, split_data in [("train", train_records), ("val", val_records), ("test", test_records)]:
    for idx, r in enumerate(split_data):
        assistant_content = ""
        for m in r.get("messages", []):
            if m.get("role") == "assistant":
                assistant_content = m.get("content", "")
        if not assistant_content:
            continue
        
        # Try finding JSON block
        json_matches = re.findall(r"\{[\s\S]*\}", assistant_content)
        for jm in json_matches:
            try:
                parsed = json.loads(jm)
                tool_name = None
                args = None
                if "action" in parsed and isinstance(parsed["action"], dict):
                    tool_name = parsed["action"].get("tool_name") or parsed["action"].get("tool")
                    args = parsed["action"].get("arguments") or parsed["action"].get("args")
                elif "tool_name" in parsed:
                    tool_name = parsed.get("tool_name")
                    args = parsed.get("arguments") or parsed.get("args")
                elif "tool" in parsed:
                    tool_name = parsed.get("tool")
                    args = parsed.get("args") or parsed.get("arguments")

                if tool_name:
                    tool_call_counts[tool_name] += 1
                    if tool_name not in registered_tools:
                        unregistered_tools[tool_name] += 1
                    else:
                        valid_tool_calls += 1
                        spec = registered_tools[tool_name]
                        spec_props = spec.parameters.get("properties", {})
                        if args and isinstance(args, dict):
                            for k in args:
                                if k not in spec_props:
                                    tool_arg_errors.append((split_name, idx, tool_name, k, list(spec_props.keys())))
            except Exception:
                pass

print(f"Total Tool Invocations Parsed: {sum(tool_call_counts.values())}")
print(f"Distinct Tool Names Called: {len(tool_call_counts)}")
print("Tool Call Counts:", tool_call_counts)
print("Unregistered Tools:", unregistered_tools)
print(f"Tool Argument Errors Count: {len(tool_arg_errors)}")
if tool_arg_errors:
    print("Sample argument errors:", tool_arg_errors[:5])

# Semantic similarity check between train and test
train_prompts = [r["messages"][1]["content"] for r in train_records]
test_prompts = [r["messages"][1]["content"] for r in test_records]

def get_tokens(text):
    return set(re.findall(r"\w+", text.lower()))

high_jaccard_pairs = []
for t_idx, t_prompt in enumerate(test_prompts):
    t_toks = get_tokens(t_prompt)
    if not t_toks:
        continue
    for tr_idx, tr_prompt in enumerate(train_prompts):
        tr_toks = get_tokens(tr_prompt)
        if not tr_toks:
            continue
        jaccard = len(t_toks & tr_toks) / len(t_toks | tr_toks)
        if jaccard > 0.85:
            high_jaccard_pairs.append((t_idx, tr_idx, jaccard, t_prompt[:60], tr_prompt[:60]))

print(f"High Jaccard (>0.85) Train-Test Pairs: {len(high_jaccard_pairs)}")
if high_jaccard_pairs:
    print("Sample high jaccard pairs:", high_jaccard_pairs[:3])
