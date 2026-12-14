"""
SAM Image Intelligence — Dataset Deduplication & Leakage Detection Tool

Computes perceptual hashes (dHash and aHash) using pure NumPy and Pillow.
Detects:
1. Exact duplicates (Hamming distance == 0).
2. Near-duplicates (Hamming distance <= threshold).
3. Cross-split data leakage (preventing validation/test contamination from training).
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
from PIL import Image


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Computes 64-bit difference hash (dHash) tracking horizontal gradient differences."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.array(gray, dtype=np.int32)
    diff = pixels[:, 1:] > pixels[:, :-1]
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])


def compute_ahash(image: Image.Image, hash_size: int = 8) -> int:
    """Computes 64-bit average hash (aHash) comparing pixels against mean intensity."""
    gray = image.convert("L").resize((hash_size, hash_size), Image.Resampling.BILINEAR)
    pixels = np.array(gray, dtype=np.float32)
    avg = pixels.mean()
    diff = pixels > avg
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])


def hamming_distance(h1: int, h2: int) -> int:
    """Computes bitwise Hamming distance between two integer hashes."""
    return bin(h1 ^ h2).count("1")


class DatasetDeduplicator:
    def __init__(self, dataset_dir: Path, threshold: int = 5):
        self.dataset_dir = Path(dataset_dir)
        self.threshold = threshold
        self.image_extensions = {".png", ".jpg", ".jpeg", ".webp"}
        self.records: List[Dict[str, Any]] = []

    def scan_dataset(self) -> List[Dict[str, Any]]:
        """Scans dataset directory, computing dHash and aHash for every valid image."""
        self.records = []
        for img_path in sorted(self.dataset_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in self.image_extensions:
                try:
                    with Image.open(img_path) as img:
                        img_rgb = img.convert("RGB")
                        dh = compute_dhash(img_rgb)
                        ah = compute_ahash(img_rgb)
                        
                        # Infer split if inside subfolder
                        rel_parts = img_path.relative_to(self.dataset_dir).parts
                        split = rel_parts[0] if len(rel_parts) > 1 and rel_parts[0] in {"train", "val", "test"} else "unassigned"

                        self.records.append({
                            "path": str(img_path.resolve()),
                            "rel_path": str(img_path.relative_to(self.dataset_dir)),
                            "filename": img_path.name,
                            "split": split,
                            "dhash": dh,
                            "ahash": ah,
                            "size": img_rgb.size,
                        })
                except Exception as e:
                    print(f"[!] Warning: Failed to process {img_path.name}: {e}")

        print(f"[*] Scanned {len(self.records)} images in {self.dataset_dir}")
        return self.records

    def find_duplicates(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Finds intra-dataset near-duplicates and cross-split leakage."""
        duplicates = []
        leakages = []
        n = len(self.records)

        for i in range(n):
            for j in range(i + 1, n):
                r1 = self.records[i]
                r2 = self.records[j]
                dist_d = hamming_distance(r1["dhash"], r2["dhash"])
                dist_a = hamming_distance(r1["ahash"], r2["ahash"])

                min_dist = min(dist_d, dist_a)
                if min_dist <= self.threshold:
                    match_info = {
                        "image_1": r1["rel_path"],
                        "split_1": r1["split"],
                        "image_2": r2["rel_path"],
                        "split_2": r2["split"],
                        "dhash_distance": dist_d,
                        "ahash_distance": dist_a,
                        "min_distance": min_dist,
                        "is_exact": (min_dist == 0),
                    }
                    duplicates.append(match_info)

                    # Check for cross-split leakage
                    if r1["split"] != r2["split"] and r1["split"] != "unassigned" and r2["split"] != "unassigned":
                        leakages.append(match_info)

        return duplicates, leakages

    def run_report(self, output_report_path: Path) -> Dict[str, Any]:
        """Generates comprehensive JSON deduplication and leakage report."""
        if not self.records:
            self.scan_dataset()

        duplicates, leakages = self.find_duplicates()

        report = {
            "total_images_scanned": len(self.records),
            "threshold_hamming": self.threshold,
            "total_near_duplicates_found": len(duplicates),
            "cross_split_leakages_found": len(leakages),
            "status": "PASSED" if len(leakages) == 0 else "FAILED_LEAKAGE_DETECTED",
            "cross_split_leakage_details": leakages,
            "all_duplicate_pairs": duplicates,
        }

        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"[+] Deduplication report generated: {output_report_path.resolve()}")
        print(f"    Total Images: {report['total_images_scanned']}")
        print(f"    Near Duplicates: {report['total_near_duplicates_found']}")
        print(f"    Cross-Split Leakages: {report['cross_split_leakages_found']} ({report['status']})")

        return report


def main():
    parser = argparse.ArgumentParser(description="SAM Dataset Deduplication & Leakage Checker")
    parser.add_argument("--dataset_dir", required=True, help="Directory containing dataset images")
    parser.add_argument("--threshold", type=int, default=5, help="Hamming distance threshold for near-duplicates (default: 5)")
    parser.add_argument("--output", default="experiments/image_generation/reports/deduplication_report.json", help="Report output path")

    args = parser.parse_args()
    dedup = DatasetDeduplicator(dataset_dir=Path(args.dataset_dir), threshold=args.threshold)
    dedup.run_report(output_report_path=Path(args.output))


if __name__ == "__main__":
    main()
