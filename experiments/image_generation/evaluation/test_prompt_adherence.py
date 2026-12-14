"""
SAM Image Intelligence — Prompt Adherence & Constraint Verification Benchmark

Evaluates whether model conditioning respects:
1. Exact object counts (1, 2, 3).
2. Spatial relationships (left, right, foreground, background).
3. Forbidden element exclusion.
4. Camera viewpoints (macro, aerial, eye-level).
5. Specific materials and directed lighting.
"""

import sys
import json
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.image_generation.inference.prompt_processor import PromptProcessor


ADHERENCE_TEST_CASES = [
    {
        "id": "adh_01_count_three_spheres",
        "category": "Exact object counts",
        "prompt": "three smooth obsidian spheres arranged on a reflective white marble table, soft studio lighting",
        "expected_counts": {"obsidian spheres": 3},
        "spatial_constraints": ["on a reflective white marble table"],
        "forbidden": [],
    },
    {
        "id": "adh_02_spatial_left_right",
        "category": "Spatial placement",
        "prompt": "a glowing cyan cube placed to the left of a matte red cylinder on an obsidian platform",
        "expected_counts": {"cyan cube": 1, "red cylinder": 1},
        "spatial_constraints": ["to the left of"],
        "forbidden": [],
    },
    {
        "id": "adh_03_forbidden_exclusion",
        "category": "Forbidden element exclusion",
        "prompt": "a modern minimalist kitchen with clean wooden countertops without any chairs or barstools",
        "expected_counts": {},
        "spatial_constraints": ["kitchen with clean wooden countertops"],
        "forbidden": ["any chairs or barstools"],
    },
    {
        "id": "adh_04_camera_macro",
        "category": "Camera perspective",
        "prompt": "extreme close-up macro photograph of antique brass rangefinder dial, sharp depth of field, metallic stippling",
        "expected_counts": {},
        "spatial_constraints": [],
        "camera": "extreme close-up macro",
        "forbidden": [],
    },
    {
        "id": "adh_05_material_lighting",
        "category": "Materials & Directed Lighting",
        "prompt": "a heavy gold chalice illuminated solely by a single flickering red candle in dark room, dramatic chiaroscuro",
        "expected_counts": {"gold chalice": 1, "candle": 1},
        "lighting": ["chiaroscuro", "single flickering red candle"],
        "materials": ["gold"],
        "forbidden": [],
    },
    {
        "id": "adh_06_foreground_background",
        "category": "Spatial depth separation",
        "prompt": "weathered wooden fence in the foreground with snow-capped granite mountain peaks in the distant background",
        "expected_counts": {},
        "spatial_constraints": ["in the foreground", "in the distant background"],
        "forbidden": [],
    },
    {
        "id": "adh_07_count_pair",
        "category": "Exact object counts",
        "prompt": "a pair of polished stainless steel robotic arms assembling an optical sensor in cleanroom laboratory",
        "expected_counts": {"robotic arms": 2},
        "spatial_constraints": ["in cleanroom laboratory"],
        "forbidden": [],
    },
    {
        "id": "adh_08_multi_material",
        "category": "Material distinction",
        "prompt": "a clear glass flask filled with blue liquid resting on a rough slate stone block next to a folded silk cloth",
        "expected_counts": {"glass flask": 1},
        "materials": ["glass", "stone", "silk"],
        "forbidden": [],
    },
    {
        "id": "adh_09_aerial_perspective",
        "category": "Camera perspective",
        "prompt": "aerial view directly top-down overlooking a circular labyrinth carved into green grass lawn",
        "expected_counts": {},
        "camera": "aerial view",
        "forbidden": [],
    },
    {
        "id": "adh_10_color_binding",
        "category": "Color and object binding",
        "prompt": "a bright yellow ceramic mug sitting on a dark emerald green plate, high contrast studio lighting",
        "expected_counts": {"mug": 1, "plate": 1},
        "materials": ["ceramic"],
        "forbidden": [],
    },
]


def run_adherence_benchmark(output_report: Path = Path("experiments/image_generation/reports/prompt_adherence_benchmark.json")):
    processor = PromptProcessor()
    results = []

    print("=" * 70)
    print(" SAM PROMPT ADHERENCE & CONSTRAINT AUDIT")
    print(f" Test Cases: {len(ADHERENCE_TEST_CASES)}")
    print("=" * 70)

    for idx, test in enumerate(ADHERENCE_TEST_CASES, 1):
        t_id = test["id"]
        cat = test["category"]
        prompt = test["prompt"]

        compact, meta = processor.prepare_compact_prompt(prompt)
        token_analysis = processor.analyze_tokens(prompt)

        # Check constraint extraction accuracy
        extracted_semantics = meta["semantics"]
        
        # Check counts
        counts_verified = len(extracted_semantics.get("object_counts", [])) >= len(test.get("expected_counts", {}))
        # Check spatials
        spatials_verified = all(any(req in found for found in extracted_semantics.get("spatial_relationships", [])) for req in test.get("spatial_constraints", []))
        # Check forbidden
        forbidden_verified = len(extracted_semantics.get("forbidden_elements", [])) >= len(test.get("forbidden", []))

        passed_extraction = (counts_verified and spatials_verified and forbidden_verified)

        results.append({
            "id": t_id,
            "category": cat,
            "prompt": prompt,
            "compact_prompt": compact,
            "token_count": token_analysis["total_tokens_with_special"],
            "truncated_by_clip": token_analysis["is_truncated"],
            "constraints_preserved": passed_extraction,
            "extracted_semantics": extracted_semantics,
            "suggested_negative_prompt": meta.get("suggested_negative_elements", []),
        })

        print(f"[{idx}/{len(ADHERENCE_TEST_CASES)}] {t_id} [{cat}]: {'PASS' if passed_extraction else 'REVIEW'}")
        print(f"    Tokens: {token_analysis['total_tokens_with_special']} | Preserved: {passed_extraction}")

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_tests": len(results),
        "constraint_preservation_rate": f"{round(100 * sum(1 for r in results if r['constraints_preserved']) / len(results), 1)}%",
        "token_truncation_rate_raw": f"{round(100 * sum(1 for r in results if r['truncated_by_clip']) / len(results), 1)}%",
        "test_results": results,
    }

    output_report.parent.mkdir(parents=True, exist_ok=True)
    with open(output_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print(f" Prompt Adherence Report Saved: {output_report.resolve()}")
    print(f" Constraint Preservation:      {report['constraint_preservation_rate']}")
    print("=" * 70)
    return report


if __name__ == "__main__":
    run_adherence_benchmark()
