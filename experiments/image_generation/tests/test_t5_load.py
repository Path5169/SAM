import time
import torch
import safetensors.torch
from transformers import T5Config, T5EncoderModel, T5TokenizerFast
import optimum.quanto

t0 = time.time()
cfg = T5Config.from_pretrained('experiments/image_generation/checkpoints/flux_schnell/t5_fp8')

with torch.device('meta'):
    model = T5EncoderModel(cfg)

state_dict = safetensors.torch.load_file('experiments/image_generation/checkpoints/flux_schnell/t5_fp8/model.safetensors')

qmap = {}
for k in state_dict.keys():
    if k.endswith('.weight._data'):
        mod_name = k[:-len('.weight._data')]
        qmap[mod_name] = {'weights': 'qfloat8', 'activations': None}

optimum.quanto.requantize(model, state_dict, qmap, device=torch.device('cpu'))
print(f"SUCCESS! T5-XXL FP8 instantiated on CPU in {time.time() - t0:.2f}s")

# Test forward pass with tokenizer
tok = T5TokenizerFast.from_pretrained('Niansuh/FLUX.1-schnell', subfolder='tokenizer_2')
inputs = tok(["A beautiful mechanical chronometer clockwork heart with glowing cyan crystal core"], return_tensors="pt")
print(f"Input tokens: {inputs.input_ids.shape}")

with torch.no_grad():
    t_fwd = time.time()
    outputs = model(inputs.input_ids)
    print(f"Forward pass completed in {time.time() - t_fwd:.2f}s!")
    print(f"Output embeddings shape: {outputs.last_hidden_state.shape}, dtype: {outputs.last_hidden_state.dtype}")
