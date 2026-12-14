"""
Actual local LoRA/QLoRA training seam for SAM.

Supported here:
  * Hugging Face Transformers model directories containing config.json.
  * PEFT LoRA adapters.
  * 4-bit / 8-bit bitsandbytes quantization when CUDA + bitsandbytes work.
  * TRL SFTTrainer for conversational {"messages": [...]} JSONL.

GGUF/Ollama models are intentionally not loaded through Transformers. They
must be fine-tuned with their native training/export workflow first, then
registered in SAM as the resulting HF-compatible model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .model_selection import LoraPlan, ModelSelection


@dataclass(slots=True)
class TrainResult:
    adapter_path: Path
    examples_used: int
    base_model_path: str
    lora_plan: LoraPlan | None = None


def _load_examples(week_dir: Path, categories: tuple[str, ...]) -> list[dict]:
    examples: list[dict] = []
    # New conversational SFT dataset takes precedence when present.
    combined = week_dir / "sft.jsonl"
    if combined.exists():
        for line in combined.read_text(encoding="utf-8").splitlines():
            if line.strip():
                examples.append(json.loads(line))
        return examples

    # Backward-compatible category loader.
    for cat in categories:
        f = week_dir / f"{cat}.jsonl"
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                examples.append(json.loads(line))
    return examples


def _is_hf_model(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").exists()


def _pick_target_modules(model) -> list[str]:
    names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    for candidates in (
        ["q_proj", "v_proj"],
        ["q_proj", "k_proj", "v_proj", "o_proj"],
        ["query_key_value"],
        ["c_attn"],
        ["Wqkv"],
    ):
        found = [x for x in candidates if x in names]
        if len(found) >= 2 or found == ["c_attn"] or found == ["query_key_value"] or found == ["Wqkv"]:
            return found
    raise RuntimeError("Could not identify attention projection modules for LoRA in this model.")


def _quant_kwargs(quantization: str):
    import torch
    if quantization not in {"4bit", "8bit"} or not torch.cuda.is_available():
        return {}
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError("bitsandbytes/transformers are required for quantized training") from exc
    if quantization == "4bit":
        return {"quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_use_double_quant=True,
        ), "device_map": "auto"}
    return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True), "device_map": "auto"}


def run_lora_finetune(
    week_dir: Path,
    categories: tuple[str, ...],
    selection: ModelSelection,
    lora_plan: LoraPlan,
    output_dir: Path,
    week_id: str,
) -> TrainResult:
    if not selection.ok:
        adapter_path = output_dir / f"adapter_{week_id}"
        adapter_path.mkdir(parents=True, exist_ok=True)
        (adapter_path / "SKIPPED").write_text(f"no usable base model: {selection.reason}")
        return TrainResult(adapter_path, 0, "none", lora_plan)

    base_model_path = Path(str(selection.model_path))
    examples = _load_examples(week_dir, categories)
    adapter_path = output_dir / f"adapter_{week_id}"
    adapter_path.mkdir(parents=True, exist_ok=True)

    if len(examples) < 20:
        (adapter_path / "SKIPPED").write_text(
            f"only {len(examples)} examples this week; below minimum, skipped training"
        )
        return TrainResult(adapter_path, len(examples), str(base_model_path), lora_plan)

    if not _is_hf_model(base_model_path):
        (adapter_path / "SKIPPED").write_text(
            "selected model is not an HF Transformers directory (config.json missing). "
            "GGUF/Ollama models require a native training/export workflow before PEFT."
        )
        return TrainResult(adapter_path, len(examples), str(base_model_path), lora_plan)

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from trl import SFTTrainer
    except ImportError as exc:
        (adapter_path / "SKIPPED").write_text(
            f"fine-tuning dependencies missing: {exc}. Install config/dependencies/requirements-finetune.txt"
        )
        return TrainResult(adapter_path, len(examples), str(base_model_path), lora_plan)

    # Keep only the field SFTTrainer needs; conversation_id remains useful in
    # the source dataset but should not become an accidental training column.
    rows = [{"messages": x["messages"]} for x in examples if isinstance(x.get("messages"), list)]
    if len(rows) < 20:
        (adapter_path / "SKIPPED").write_text("fewer than 20 valid conversational examples")
        return TrainResult(adapter_path, len(rows), str(base_model_path), lora_plan)

    tokenizer = AutoTokenizer.from_pretrained(str(base_model_path), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = _quant_kwargs(lora_plan.quantization)
    if not model_kwargs and torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(str(base_model_path), **model_kwargs)

    if lora_plan.quantization in {"4bit", "8bit"} and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)

    targets = _pick_target_modules(model)
    peft_config = LoraConfig(
        r=lora_plan.rank,
        lora_alpha=lora_plan.alpha,
        lora_dropout=0.05,
        target_modules=targets,
        task_type="CAUSAL_LM",
        bias="none",
    )

    dataset = Dataset.from_list(rows)
    train_args = TrainingArguments(
        output_dir=str(adapter_path / "trainer_tmp"),
        num_train_epochs=2,
        per_device_train_batch_size=lora_plan.batch_size,
        gradient_accumulation_steps=lora_plan.gradient_accumulation,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        gradient_checkpointing=True,
        fp16=bool(torch.cuda.is_available() and not torch.cuda.is_bf16_supported()),
        bf16=bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        remove_unused_columns=False,
    )

    # TRL has renamed tokenizer/processing arguments across releases.
    import inspect
    kwargs = dict(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        args=train_args,
        max_seq_length=4096,
    )
    params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in params:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in params:
        kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in params:
        # Conversational datasets are auto-formatted by recent TRL versions;
        # older versions may expose this parameter but don't require it here.
        pass

    trainer = SFTTrainer(**kwargs)
    trainer.train()
    trainer.save_model(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    (adapter_path / "TRAINING_METADATA.json").write_text(json.dumps({
        "base_model_path": str(base_model_path),
        "examples_used": len(rows),
        "week_id": week_id,
        "lora": {
            "rank": lora_plan.rank,
            "alpha": lora_plan.alpha,
            "quantization": lora_plan.quantization,
            "target_modules": targets,
        },
    }, indent=2), encoding="utf-8")

    return TrainResult(adapter_path, len(rows), str(base_model_path), lora_plan)
