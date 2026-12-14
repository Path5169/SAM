"""
SAM Image Intelligence — Pilot Dataset Generator

Generates a legally unimpeachable, locally created pilot dataset for SAM visual intelligence training:
- Procedural sci-fi holographic interfaces, glowing cybernetic cores, and nebula landscapes.
- High visual variance and distinct geometric & color motifs.
- Accompanied by descriptive, high-quality prompt captions.
- 100% local provenance (CC0-1.0 Public Domain equivalent).
"""

import math
from pathlib import Path
from PIL import Image, ImageDraw


def generate_pilot_dataset(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    samples = [
        {
            "id": "sam_holo_core_001",
            "caption": "a glowing cyan holographic spherical core suspended in dark space with glowing concentric rings, cybernetic interface, high contrast, 8k",
            "draw": lambda draw, w, h: [
                draw.rectangle([0, 0, w, h], fill=(10, 15, 25)),
                [draw.ellipse([w//2 - r, h//2 - r, w//2 + r, h//2 + r], outline=(0, 200 + int(55 * math.sin(r)), 255), width=3) for r in range(40, 220, 25)],
                draw.ellipse([w//2 - 50, h//2 - 50, w//2 + 50, h//2 + 50], fill=(0, 255, 240)),
            ]
        },
        {
            "id": "sam_amber_reactor_002",
            "caption": "an amber glowing fusion reactor lattice with hexagonal power conduits, dark metallic background, warm volumetric lighting, photorealistic",
            "draw": lambda draw, w, h: [
                draw.rectangle([0, 0, w, h], fill=(20, 15, 10)),
                [draw.regular_polygon((w//2, h//2, r), 6, outline=(255, 160 + int(90 * math.cos(r)), 30), width=4) for r in range(50, 240, 30)],
                draw.regular_polygon((w//2, h//2, 45), 6, fill=(255, 200, 50)),
            ]
        },
        {
            "id": "sam_emerald_matrix_003",
            "caption": "a vivid emerald green cybernetic matrix cube floating over dark reflections, glowing data grid, neon green lighting, futuristic digital asset",
            "draw": lambda draw, w, h: [
                draw.rectangle([0, 0, w, h], fill=(5, 20, 10)),
                [draw.line([(0, y), (w, y)], fill=(0, 80, 40), width=1) for y in range(0, h, 32)],
                [draw.line([(x, 0), (x, h)], fill=(0, 80, 40), width=1) for x in range(0, w, 32)],
                draw.rectangle([w//2 - 80, h//2 - 80, w//2 + 80, h//2 + 80], outline=(0, 255, 128), width=5),
                draw.rectangle([w//2 - 40, h//2 - 40, w//2 + 40, h//2 + 40], fill=(50, 255, 180)),
            ]
        },
        {
            "id": "sam_crimson_portal_004",
            "caption": "a deep crimson circular hyperspace portal surrounded by red solar flares and dark cosmic dust, dramatic cinematic lighting, concept art",
            "draw": lambda draw, w, h: [
                draw.rectangle([0, 0, w, h], fill=(25, 5, 8)),
                [draw.ellipse([w//2 - r, h//2 - r, w//2 + r, h//2 + r], outline=(255, 30 + int(70 * math.sin(r)), 50), width=4) for r in range(60, 230, 28)],
                draw.ellipse([w//2 - 45, h//2 - 45, w//2 + 45, h//2 + 45], fill=(255, 80, 100)),
            ]
        },
        {
            "id": "sam_violet_nebula_005",
            "caption": "a luminescent violet and magenta spiral cosmic nebula in deep space with distant glowing stars, fantasy astronomy artwork, highly detailed",
            "draw": lambda draw, w, h: [
                draw.rectangle([0, 0, w, h], fill=(15, 5, 25)),
                [draw.arc([w//2 - r, h//2 - r, w//2 + r, h//2 + r], start=i*45, end=i*45 + 180, fill=(180, 50, 255), width=3) for i, r in enumerate(range(30, 240, 20))],
                draw.ellipse([w//2 - 30, h//2 - 30, w//2 + 30, h//2 + 30], fill=(240, 180, 255)),
            ]
        },
        {
            "id": "sam_quantum_lattice_006",
            "caption": "a blue quantum crystalline lattice structure with glowing interconnected nodal points, clean sci-fi laboratory render, 8k resolution",
            "draw": lambda draw, w, h: [
                draw.rectangle([0, 0, w, h], fill=(8, 12, 28)),
                [draw.line([(w//2, h//2), (int(w//2 + 180 * math.cos(math.radians(a))), int(h//2 + 180 * math.sin(math.radians(a))))], fill=(80, 150, 255), width=3) for a in range(0, 360, 45)],
                [draw.ellipse([int(w//2 + 180 * math.cos(math.radians(a))) - 15, int(h//2 + 180 * math.sin(math.radians(a))) - 15, int(w//2 + 180 * math.cos(math.radians(a))) + 15, int(h//2 + 180 * math.sin(math.radians(a))) + 15], fill=(120, 200, 255)) for a in range(0, 360, 45)],
                draw.ellipse([w//2 - 35, h//2 - 35, w//2 + 35, h//2 + 35], fill=(200, 230, 255)),
            ]
        },
        {
            "id": "sam_solar_lens_007",
            "caption": "a golden solar flare lens with radiating sunburst beams and circular optical rings, bright cinematic lighting, atmospheric wallpaper",
            "draw": lambda draw, w, h: [
                draw.rectangle([0, 0, w, h], fill=(30, 20, 5)),
                [draw.line([(w//2, h//2), (int(w//2 + 250 * math.cos(math.radians(a))), int(h//2 + 250 * math.sin(math.radians(a))))], fill=(255, 210, 80), width=2) for a in range(0, 360, 15)],
                draw.ellipse([w//2 - 90, h//2 - 90, w//2 + 90, h//2 + 90], outline=(255, 230, 120), width=4),
                draw.ellipse([w//2 - 50, h//2 - 50, w//2 + 50, h//2 + 50], fill=(255, 250, 180)),
            ]
        },
        {
            "id": "sam_plasma_shield_008",
            "caption": "a defensive plasma energy shield with shimmering blue forcefield arcs on a dark starfield, game asset concept art, highly rendered",
            "draw": lambda draw, w, h: [
                draw.rectangle([0, 0, w, h], fill=(10, 18, 30)),
                [draw.arc([w//2 - r, h//2 - r, w//2 + r, h//2 + r], start=30, end=150, fill=(60, 180, 255), width=5) for r in range(80, 240, 35)],
                [draw.arc([w//2 - r, h//2 - r, w//2 + r, h//2 + r], start=210, end=330, fill=(60, 180, 255), width=5) for r in range(80, 240, 35)],
                draw.ellipse([w//2 - 25, h//2 - 25, w//2 + 25, h//2 + 25], fill=(160, 230, 255)),
            ]
        },
        {
            "id": "sam_dark_monolith_009",
            "caption": "a towering dark metallic alien monolith with etched glowing red hieroglyphs against a stormy horizon, epic science fiction composition",
            "draw": lambda draw, w, h: [
                draw.rectangle([0, 0, w, h], fill=(15, 12, 18)),
                draw.polygon([(w//2 - 40, h - 50), (w//2 + 40, h - 50), (w//2 + 30, 80), (w//2 - 30, 80)], fill=(30, 25, 35), outline=(60, 50, 70)),
                [draw.line([(w//2 - 20, y), (w//2 + 20, y)], fill=(255, 40, 40), width=3) for y in range(120, h - 80, 35)],
            ]
        },
        {
            "id": "sam_orbital_ring_010",
            "caption": "a massive planetary orbital ring structure encircling a midnight blue planet, realistic earthshine lighting, photorealistic hard surface sci-fi",
            "draw": lambda draw, w, h: [
                draw.rectangle([0, 0, w, h], fill=(5, 8, 15)),
                draw.ellipse([w//2 - 140, h//2 - 140, w//2 + 140, h//2 + 140], fill=(20, 45, 90)),
                draw.arc([w//2 - 230, h//2 - 80, w//2 + 230, h//2 + 80], start=0, end=360, fill=(180, 200, 220), width=6),
            ]
        },
    ]

    for item in samples:
        img = Image.new("RGB", (512, 512))
        draw = ImageDraw.Draw(img)
        item["draw"](draw, 512, 512)
        
        img_path = output_dir / f"{item['id']}.png"
        txt_path = output_dir / f"{item['id']}.txt"
        
        img.save(img_path, format="PNG")
        txt_path.write_text(item["caption"], encoding="utf-8")
        print(f"[+] Created pilot asset: {img_path.name}")

    print(f"\n[+] Generated {len(samples)} clean, legally traceable pilot samples in {output_dir.resolve()}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="experiments/image_generation/datasets/raw/sam_pilot_v1")
    args = parser.parse_args()
    generate_pilot_dataset(Path(args.out))
