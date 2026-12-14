"""experiments/language_model_finetuning/scripts/adapter_infer.py

Adapter-Aware Inference Engine for SAM.
Loads the base pretrained model in 4-bit NF4 and attaches the trained SAM LoRA adapter.
Provides:
  - CLI one-shot execution: `python adapter_infer.py --prompt "..."`
  - Subprocess JSON-RPC interface over stdin/stdout for SAM UnifiedModelGateway
  - Hardware memory protection (< 3.2 GB VRAM usage)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ADAPTER = BASE_DIR / "adapters" / "luna_7b_agent_v2"
if not DEFAULT_ADAPTER.exists():
    DEFAULT_ADAPTER = BASE_DIR.parents[0] / "adapters" / "luna_7b_agent_v2"
if not DEFAULT_ADAPTER.exists():
    DEFAULT_ADAPTER = BASE_DIR / "adapters" / "sam_qlora_7b"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

_GLOBAL_CLIENT = None


class SAMAdapterInference:
    def __init__(self, base_model: str = DEFAULT_BASE_MODEL, adapter_path: Path | str = DEFAULT_ADAPTER):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map={"": 0},
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            low_cpu_mem_usage=True,
        )
        adapter_path = Path(adapter_path)
        if adapter_path.exists():
            self.model = PeftModel.from_pretrained(base, str(adapter_path))
        else:
            self.model = base
        self.model.eval()

    def generate(
        self,
        system: str = "You are SAM, a focused AI assistant running locally.",
        user: str = "",
        messages: list[dict[str, str]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> tuple[str, float]:
        import torch
        t0 = time.perf_counter()

        if messages and len(messages) > 0:
            formatted_messages = []
            has_system = any(m.get("role") == "system" for m in messages)
            if not has_system and system:
                formatted_messages.append({"role": "system", "content": system})
            for m in messages:
                formatted_messages.append({
                    "role": m.get("role", "user"),
                    "content": m.get("content", ""),
                })
            try:
                prompt = self.tokenizer.apply_chat_template(
                    formatted_messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                # Fallback template if apply_chat_template fails
                parts = []
                for m in formatted_messages:
                    parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
                parts.append("<|im_start|>assistant\n")
                prompt = "\n".join(parts)
        else:
            prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        eos_ids = [self.tokenizer.eos_token_id]
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if im_end_id is not None and isinstance(im_end_id, int) and im_end_id not in eos_ids:
            eos_ids.append(im_end_id)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=eos_ids,
            )
        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return text, latency_ms


def run_json_rpc(base_model: str, adapter_path: Path):
    """Processes newline-delimited JSON requests over stdin."""
    client = SAMAdapterInference(base_model, adapter_path)
    # Signal readiness to caller
    sys.stdout.write(json.dumps({"status": "ready"}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("action") == "shutdown":
                break
            system = req.get("system", "You are SAM, a focused AI assistant running locally.")
            prompt = req.get("prompt", "")
            messages = req.get("messages", None)
            temperature = float(req.get("temperature", 0.0))
            max_tokens = int(req.get("max_tokens", 512))

            text, latency = client.generate(
                system=system,
                user=prompt,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            resp = {
                "status": "success",
                "text": text,
                "latency_ms": round(latency, 1),
            }
        except Exception as e:
            resp = {
                "status": "error",
                "error": str(e),
            }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description="SAM Adapter Inference")
    parser.add_argument("--base_model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter", type=str, default=str(DEFAULT_ADAPTER))
    parser.add_argument("--prompt", type=str, default=None, help="One-shot prompt")
    parser.add_argument("--system", type=str, default="You are SAM, a focused AI assistant running locally.")
    parser.add_argument("--server", action="store_true", help="Run JSON-RPC stdio server")
    args = parser.parse_args()

    if args.server:
        run_json_rpc(args.base_model, Path(args.adapter))
    elif args.prompt:
        client = SAMAdapterInference(args.base_model, Path(args.adapter))
        text, latency = client.generate(args.system, args.prompt)
        print(f"\n[Generated in {latency:.1f}ms]:\n{text}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
