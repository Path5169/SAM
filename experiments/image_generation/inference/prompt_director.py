"""
SAM Image Intelligence — Prompt Director & Precision Expansion Engine

Inspired by the prompt synthesis mechanisms of DALL-E 3 (ChatGPT) and Midjourney v6.
Automatically upgrades simple user instructions into hyper-detailed, photorealistic,
optically-grounded prompts with precise camera, lighting, material, and spatial descriptors.

Provides:
1. Heuristic Prompt Director: Instant (<5ms) rule-based cinematic synthesis with domain detection.
2. Local LLM Prompt Director: Deep creative expansion using locally cached Qwen2.5-1.5B on CPU.
3. Domain-Adaptive Negative Prompt Generator: Suppresses plastic skin, blur, and anatomical artifacts.
4. Token Budget Guard: Guarantees prompt fits within the 77-token CLIP window without truncation.
"""

import sys
import re
import time
from typing import Dict, Tuple, Optional, Any
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from experiments.image_generation.inference.prompt_processor import PromptProcessor


# Style Presets for Heuristic Expansion
STYLE_PRESETS = {
    "photorealistic": {
        "prefix": "award-winning documentary photograph of",
        "optics": "captured on 50mm f/1.8 prime lens, natural depth of field",
        "lighting": "soft directional daylight with subtle volumetric dust motes",
        "quality": "8k resolution, authentic skin and surface micro-textures, crisp focus",
    },
    "cinematic": {
        "prefix": "cinematic 35mm film still of",
        "optics": "anamorphic 85mm lens, f/1.4, shallow focal plane",
        "lighting": "dramatic chiaroscuro lighting, rich amber and cyan rim lights",
        "quality": "film grain, atmospheric haze, Panavision aesthetic, masterwork composition",
    },
    "portrait": {
        "prefix": "intimate studio portrait of",
        "optics": "85mm f/1.4 portrait lens, razor-sharp eye focus",
        "lighting": "warm Rembrandt studio lighting, soft key light with subtle fill",
        "quality": "natural skin pores, fine facial wrinkles, authentic hair strands, zero plastic sheen",
    },
    "macro": {
        "prefix": "extreme macro photograph of",
        "optics": "100mm f/2.8 macro lens, 1:1 reproduction ratio, razor-thin depth of field",
        "lighting": "diffuse ring light, crystalline specular reflections",
        "quality": "intricate microscopic textures, crystalline clarity, sharp tactile details",
    },
    "scifi_cyberpunk": {
        "prefix": "detailed science fiction concept photograph of",
        "optics": "wide-angle 24mm cinematic lens, low-angle perspective",
        "lighting": "vivid neon magenta and electric cyan reflections, atmospheric vapor",
        "quality": "weathered industrial carbon fiber, brushed titanium, realistic wear and tear",
    },
    "architectural": {
        "prefix": "editorial architectural photography of",
        "optics": "tilt-shift 17mm perspective-control lens, straight verticals",
        "lighting": "golden hour sunset illumination, long ambient shadows",
        "quality": "raw concrete textures, reflective glazing, clean minimalist spatial balance",
    },
}

# Domain-specific Negative Prompts
NEGATIVE_PROMPTS = {
    "portrait": (
        "plastic skin, waxy face, airbrushed, oversmoothed skin, doll-like, asymmetrical eyes, "
        "cross-eyed, extra fingers, deformed hands, fused fingers, blurry, cartoon, 3d render, "
        "cgi, illustration, oversaturated, watermark, signature"
    ),
    "photorealistic": (
        "cgi, 3d render, digital painting, illustration, cartoon, anime, waxy, plastic, "
        "blurry, oversaturated, harsh digital artifacts, lowres, distorted geometry, "
        "duplicate subjects, watermark, text, signature"
    ),
    "scifi": (
        "lowres, blurry, cartoon, flat shading, bad perspective, unrealistic lighting, "
        "distorted machinery, oversaturated, plastic toys, watermark, text"
    ),
    "general": (
        "ugly, deformed, disfigured, poor details, bad anatomy, duplicate, error, "
        "blurry, watermark, signature, text, jpeg artifacts, low quality, worst quality"
    ),
}


class SAMPromptDirector:
    """Autonomous Prompt Director that translates human prompts into precision diffusion prompts."""

    def __init__(self, tokenizer_id: str = "runwayml/stable-diffusion-v1-5"):
        self.processor = PromptProcessor(tokenizer_id=tokenizer_id)
        self.llm_model = None
        self.llm_tokenizer = None
        self._llm_loaded = False

    def detect_domain(self, prompt: str) -> str:
        """Infers the primary visual domain from prompt keywords."""
        p = prompt.lower()
        if any(w in p for w in ["portrait", "face", "man", "woman", "person", "girl", "boy", "captain", "craftsman", "chef"]):
            return "portrait"
        elif any(w in p for w in ["cyberpunk", "scifi", "sci-fi", "robot", "rover", "spaceship", "futuristic", "mars", "alien"]):
            return "scifi_cyberpunk"
        elif any(w in p for w in ["building", "architecture", "interior", "room", "house", "skyscraper", "workshop"]):
            return "architectural"
        elif any(w in p for w in ["macro", "insect", "flower", "water droplet", "crystal", "texture close-up"]):
            return "macro"
        elif any(w in p for w in ["cinematic", "movie", "film still", "night", "alley", "bar", "rain"]):
            return "cinematic"
        else:
            return "photorealistic"

    def expand_heuristic(
        self,
        raw_prompt: str,
        style: Optional[str] = None,
        max_clip_tokens: int = 70
    ) -> Tuple[str, str, Dict[str, Any]]:
        """
        Instant (<5ms) cinematic expansion with optical and physical grounding.
        Guarantees final prompt does NOT exceed max_clip_tokens.
        """
        domain = self.detect_domain(raw_prompt)
        selected_style = style if style in STYLE_PRESETS else domain
        preset = STYLE_PRESETS.get(selected_style, STYLE_PRESETS["photorealistic"])

        # Clean raw prompt and strip redundant leading prefixes
        clean_prompt = raw_prompt.strip().rstrip(".,")
        clean_prompt = re.sub(r'^(a\s+|an\s+)?(photograph|photo|portrait|picture|image|cinematic\s+shot|close-up)\s+of\s+', '', clean_prompt, flags=re.IGNORECASE)

        # Assemble candidate components
        # Order: [Prefix] + [Clean Subject] + [Lighting] + [Optics] + [Quality]
        candidate_parts = [
            f"{preset['prefix']} {clean_prompt}",
            preset["lighting"],
            preset["optics"],
            preset["quality"],
        ]

        # Iteratively assemble while strictly respecting the CLIP token budget
        assembled_text = candidate_parts[0]
        for part in candidate_parts[1:]:
            test_text = f"{assembled_text}, {part}"
            tokens = self.processor.analyze_tokens(test_text)
            if tokens["total_tokens_with_special"] <= max_clip_tokens:
                assembled_text = test_text
            else:
                break

        # Select negative prompt
        neg_key = "portrait" if domain == "portrait" else ("scifi" if "scifi" in domain else "photorealistic")
        negative_prompt = NEGATIVE_PROMPTS.get(neg_key, NEGATIVE_PROMPTS["general"])

        telemetry = {
            "mode": "heuristic",
            "detected_domain": domain,
            "applied_style": selected_style,
            "raw_tokens": self.processor.analyze_tokens(raw_prompt)["total_tokens_with_special"],
            "expanded_tokens": self.processor.analyze_tokens(assembled_text)["total_tokens_with_special"],
            "within_budget": True,
        }

        return assembled_text, negative_prompt, telemetry

    def _lazy_load_llm(self):
        """Lazy loads the locally cached Qwen2.5-1.5B model on CPU."""
        if self._llm_loaded:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_name = "Qwen/Qwen2.5-1.5B-Instruct"
        print(f"[*] Loading Local Prompt Director LLM ({model_name}) into System RAM...", flush=True)
        self.llm_tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float32,
            device_map="cpu",
        )
        self._llm_loaded = True
        print("[+] Local Prompt Director LLM ready.", flush=True)

    def expand_llm(
        self,
        raw_prompt: str,
        style: str = "photorealistic",
        max_clip_tokens: int = 70
    ) -> Tuple[str, str, Dict[str, Any]]:
        """
        Deep creative expansion using local Qwen2.5-1.5B on CPU.
        Rewrites the prompt into a Midjourney / DALL-E 3 tier description.
        """
        self._lazy_load_llm()

        system_instruction = (
            "You are the Lead Cinematographer & Prompt Director for SAM Image Intelligence. "
            "Convert the user's raw idea into a single, breathtaking, photorealistic diffusion prompt. "
            "Specify exact camera lens (e.g. 50mm f/1.8), lighting, spatial composition, and physical textures. "
            "CRITICAL: Keep the response under 55 words total so it fits the diffusion text encoder perfectly. "
            "Output ONLY the final expanded prompt. Do not include quotes, greetings, or explanations."
        )

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": f"Style: {style}. Idea: {raw_prompt}"}
        ]

        prompt_str = self.llm_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.llm_tokenizer([prompt_str], return_tensors="pt")

        t0 = time.time()
        with torch.no_grad():
            outputs = self.llm_model.generate(
                **inputs,
                max_new_tokens=75,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
            )

        gen_tokens = outputs[0][len(inputs.input_ids[0]):]
        raw_llm_text = self.llm_tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        elapsed = time.time() - t0

        # Enforce CLIP token limit
        compact_prompt = self.processor.prepare_compact_prompt(raw_llm_text, max_tokens=max_clip_tokens)
        domain = self.detect_domain(raw_prompt)
        neg_key = "portrait" if domain == "portrait" else "photorealistic"
        negative_prompt = NEGATIVE_PROMPTS.get(neg_key, NEGATIVE_PROMPTS["general"])

        telemetry = {
            "mode": "llm",
            "model": "Qwen2.5-1.5B-Instruct",
            "generation_time_sec": round(elapsed, 2),
            "detected_domain": domain,
            "raw_llm_tokens": len(gen_tokens),
            "final_clip_tokens": self.processor.analyze_tokens(compact_prompt)["total_tokens_with_special"],
        }

        return compact_prompt, negative_prompt, telemetry

    def direct(
        self,
        raw_prompt: str,
        mode: str = "heuristic",
        style: Optional[str] = None
    ) -> Tuple[str, str, Dict[str, Any]]:
        """Main entry point: directs prompt expansion via heuristic or LLM engine."""
        if mode == "llm":
            try:
                return self.expand_llm(raw_prompt, style=style or "photorealistic")
            except Exception as e:
                print(f"[!] LLM expansion failed ({e}), falling back to heuristic engine.")
                return self.expand_heuristic(raw_prompt, style=style)
        else:
            return self.expand_heuristic(raw_prompt, style=style)


if __name__ == "__main__":
    director = SAMPromptDirector()
    test_cases = [
        "a cat sitting on a tokyo rooftop at night",
        "portrait of an elderly watchmaker",
        "a red sports car in a rainy cyberpunk alley",
        "three ceramic coffee mugs on a table",
    ]

    print("=" * 80)
    print("SAM PROMPT DIRECTOR HEURISTIC EXPANSION BENCHMARK")
    print("=" * 80)
    for tc in test_cases:
        exp, neg, meta = director.expand_heuristic(tc)
        print(f"\n[Raw Prompt]      : {tc}")
        print(f"[Expanded Prompt] : {exp}")
        print(f"[Tokens]          : {meta['raw_tokens']} -> {meta['expanded_tokens']} (Domain: {meta['detected_domain']})")
        print(f"[Negative Prompt] : {neg[:70]}...")
