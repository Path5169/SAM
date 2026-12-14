import time
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    llm_int8_enable_fp32_cpu_offload=True,
)

print("Pre-load free VRAM (MB):", (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)) / (1024**2))
print("Attempting to load Qwen/Qwen2.5-7B-Instruct with device_map={'': 0}...")

t0 = time.perf_counter()
try:
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
    )
    duration = time.perf_counter() - t0
    alloc_mb = torch.cuda.memory_allocated(0) / (1024**2)
    max_mb = torch.cuda.max_memory_allocated(0) / (1024**2)
    print(f"SUCCESS in {duration:.1f}s!")
    print(f"Allocated VRAM: {alloc_mb:.1f} MB | Peak VRAM: {max_mb:.1f} MB")
except Exception as e:
    print(f"FAILED with device_map={{'': 0}}: {type(e)}: {e}")
