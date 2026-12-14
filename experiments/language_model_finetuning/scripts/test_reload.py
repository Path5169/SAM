import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

base_name = 'Qwen/Qwen2.5-7B-Instruct'
adapter_dir = 'adapters/luna_7b_agent_v2'

print('Loading Qwen2.5-7B-Instruct in 4-bit NF4 with device_map={"": 0}...')
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(base_name, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(
    base_name,
    quantization_config=bnb_config,
    device_map={'': 0}
)
print('Loading LoRA adapter from:', adapter_dir)
model = PeftModel.from_pretrained(model, adapter_dir)
model.eval()

prompt = "<|im_start|>system\nYou are Luna, SAM's autonomous agentic intelligence.<|im_end|>\n<|im_start|>user\nRead config.json and list its keys.<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
res = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print('Inference generated output:\n', res)
print('GPU VRAM allocated (MB):', torch.cuda.memory_allocated() / (1024*1024))
print('GPU VRAM reserved (MB):', torch.cuda.memory_reserved() / (1024*1024))
