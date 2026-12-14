"""
SAM Image Intelligence — Dataset Quality & Hygiene Inspector

Audits image and caption quality:
1. Image integrity, resolution, aspect ratio, dynamic range, and blurriness.
2. Caption length, specificity, multi-element coverage, and spam word detection.
3. Metadata sidecar completeness (provenance, license, accession).
4. Assigns composite quality score (0.0 to 1.0) and records rejection reasons.
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Tuple
import numpy as np
from PIL import Image

# Banned boilerplate / low-effort tags
BANNED_SPAM_PHRASES = [
    "trending on artstation",
    "masterpiece",
    "award winning",
    "unreal engine 5",
    "octane render",
    "8k resolution",
    "hyperrealistic",
    "photorealistic 8k",
]


def evaluate_image_quality(img: Image.Image, min_dim: int = 512) -> Tuple[float, List[str]]:
    """Evaluates image resolution, contrast, dynamic range, and edge sharpness."""
    reasons = []
    score = 1.0

    w, h = img.size
    if w < min_dim or h < min_dim:
        reasons.append(f"Resolution too low: {w}x{h} (required >= {min_dim}x{min_dim})")
        score -= 0.4

    aspect_ratio = max(w, h) / min(w, h)
    if aspect_ratio > 2.0:
        reasons.append(f"Extreme aspect ratio ({aspect_ratio:.2f})")
        score -= 0.3

    # Check color variance / dynamic range
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    std_dev = arr.std()
    if std_dev < 15.0:
        reasons.append(f"Severely low contrast / nearly monochromatic (std_dev={std_dev:.1f})")
        score -= 0.5

    # High frequency edge sharpness (simple gradient difference approximation)
    gray = np.array(img.convert("L"), dtype=np.float32)
    gx = np.abs(gray[:, 1:] - gray[:, :-1]).mean()
    gy = np.abs(gray[1:, :] - gray[:-1, :]).mean()
    sharpness = (gx + gy) / 2.0

    if sharpness < 2.5:
        reasons.append(f"Severely blurred or untextured image (sharpness={sharpness:.2f})")
        score -= 0.3

    return max(0.0, score), reasons


def evaluate_caption_quality(caption: str) -> Tuple[float, List[str]]:
    """Evaluates caption descriptiveness, word count, token limits, and spam."""
    reasons = []
    score = 1.0

    if not caption or not caption.strip():
        return 0.0, ["Caption is empty or missing"]

    caption_lower = caption.lower().strip()
    words = caption_lower.split()
    word_count = len(words)

    if word_count < 8:
        reasons.append(f"Caption too brief ({word_count} words; minimum 8 recommended)")
        score -= 0.3
    elif word_count > 70:
        reasons.append(f"Caption risks CLIP 77-token truncation ({word_count} words; max 70 recommended)")
        score -= 0.2

    # Check for low-effort buzzwords
    for spam in BANNED_SPAM_PHRASES:
        if spam in caption_lower:
            reasons.append(f"Contains generic boilerplate buzzword: '{spam}'")
            score -= 0.15

    # Check for presence of key visual descriptors (lighting, material, setting, perspective)
    descriptors = {
        "lighting": ["light", "sun", "shadow", "glow", "dusk", "dark", "bright", "chiaroscuro", "illuminat", "golden", "lamp", "candle"],
        "material/color": ["wood", "metal", "stone", "silk", "glass", "gold", "cloth", "ceramic", "leather", "bronze", "white", "black", "blue", "red", "green"],
        "composition/setting": ["room", "landscape", "table", "street", "wall", "sky", "background", "foreground", "center", "portrait", "interior", "exterior"],
    }
    missing_aspects = []
    for aspect, terms in descriptors.items():
        if not any(term in caption_lower for term in terms):
            missing_aspects.append(aspect)

    if len(missing_aspects) >= 2:
        reasons.append(f"Lacks rich descriptive detail (missing mentions of {', '.join(missing_aspects)})")
        score -= 0.2

    return max(0.0, score), reasons


class QualityInspector:
    def __init__(self, dataset_dir: Path, min_dim: int = 512):
        self.dataset_dir = Path(dataset_dir)
        self.min_dim = min_dim
        self.image_extensions = {".png", ".jpg", ".jpeg", ".webp"}

    def inspect_dataset(self) -> Dict[str, Any]:
        results = []
        total_valid = 0
        total_rejected = 0

        for img_path in sorted(self.dataset_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in self.image_extensions:
                txt_path = img_path.with_suffix(".txt")
                if not txt_path.exists():
                    txt_path = self.dataset_dir / "captions" / f"{img_path.stem}.txt"

                json_path = img_path.with_suffix(".json")
                if not json_path.exists():
                    json_path = self.dataset_dir / "metadata" / f"{img_path.stem}.json"

                entry_issues = []
                img_score = 0.0
                cap_score = 0.0

                # 1. Audit Image
                try:
                    with Image.open(img_path) as img:
                        img_score, img_issues = evaluate_image_quality(img, self.min_dim)
                        entry_issues.extend(img_issues)
                except Exception as e:
                    entry_issues.append(f"Image file corrupted or unreadable: {e}")
                    img_score = 0.0

                # 2. Audit Caption
                caption = ""
                if txt_path.exists():
                    try:
                        caption = txt_path.read_text(encoding="utf-8").strip()
                        cap_score, cap_issues = evaluate_caption_quality(caption)
                        entry_issues.extend(cap_issues)
                    except Exception as e:
                        entry_issues.append(f"Caption file read error: {e}")
                else:
                    entry_issues.append("Missing .txt caption file")
                    cap_score = 0.0

                # 3. Audit Metadata Sidecar
                meta = {}
                meta_issues = []
                if json_path.exists():
                    try:
                        with open(json_path, "r", encoding="utf-8") as f:
                            meta = json.load(f)
                        if "license" not in meta:
                            meta_issues.append("Missing 'license' field in metadata")
                        if "source" not in meta:
                            meta_issues.append("Missing 'source' field in metadata")
                    except Exception as e:
                        meta_issues.append(f"Corrupted metadata JSON: {e}")
                else:
                    meta_issues.append("Missing .json metadata sidecar")

                entry_issues.extend(meta_issues)
                composite_score = round(img_score * 0.5 + cap_score * 0.5, 2)
                is_passed = (composite_score >= 0.70 and len([i for i in entry_issues if "corrupted" in i or "Missing" in i]) == 0)

                if is_passed:
                    total_valid += 1
                else:
                    total_rejected += 1

                results.append({
                    "image": str(img_path.relative_to(self.dataset_dir)),
                    "composite_quality_score": composite_score,
                    "passed": is_passed,
                    "caption": caption[:100] + ("..." if len(caption) > 100 else ""),
                    "rejection_reasons": entry_issues if not is_passed else [],
                    "metadata_present": json_path.exists(),
                    "license": meta.get("license", "Unknown"),
                })

        summary = {
            "total_inspected": len(results),
            "passed_quality_gate": total_valid,
            "rejected_quality_gate": total_rejected,
            "pass_rate_percentage": round(100 * total_valid / len(results), 1) if results else 0.0,
            "results": results,
        }
        return summary


def main():
    parser = argparse.ArgumentParser(description="SAM Dataset Quality Inspector")
    parser.add_argument("--dataset_dir", required=True, help="Directory containing dataset images and captions")
    parser.add_argument("--output", default="experiments/image_generation/reports/dataset_quality_report.json", help="Report output path")
    parser.add_argument("--min_dim", type=int, default=512, help="Minimum width/height")

    args = parser.parse_args()
    inspector = QualityInspector(dataset_dir=Path(args.dataset_dir), min_dim=args.min_dim)
    report = inspector.inspect_dataset()

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[+] Quality audit complete! Results saved to: {out_p.resolve()}")
    print(f"    Total Inspected: {report['total_inspected']}")
    print(f"    Passed:          {report['passed_quality_gate']} ({report['pass_rate_percentage']}%)")
    print(f"    Rejected:        {report['rejected_quality_gate']}")


if __name__ == "__main__":
    main()
