"""
SAM Image Intelligence — Dataset Preparation & Processing Pipeline

Converts raw source images into standardized training-ready datasets:
- High-quality Lanczos cropping/resizing to standard resolution (default 512x512).
- RGB color space normalization.
- Caption pairing and sidecar file generation.
- Stratified train/val splitting.
- Manifest generation with cryptographic SHA-256 hashes and license provenance.
"""

import os
import sys
import json
import shutil
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from PIL import Image


def compute_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def smart_resize_and_crop(image: Image.Image, target_size: Tuple[int, int] = (512, 512)) -> Image.Image:
    """Center-crops and resizes an image to target resolution while preserving aspect ratio."""
    image = image.convert("RGB")
    target_w, target_h = target_size
    img_w, img_h = image.size

    # Calculate scale factor to cover the target box
    scale = max(target_w / img_w, target_h / img_h)
    new_w = int(round(img_w * scale))
    new_h = int(round(img_h * scale))

    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Center crop
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    right = left + target_w
    bottom = top + target_h

    cropped = resized.crop((left, top, right, bottom))
    return cropped


class DatasetPreparer:
    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        dataset_id: str,
        license_name: str = "CC0-1.0",
        source_description: str = "Internal SAM Asset Pipeline",
        val_ratio: float = 0.2,
        target_resolution: Tuple[int, int] = (512, 512),
        seed: int = 42,
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.dataset_id = dataset_id
        self.license_name = license_name
        self.source_description = source_description
        self.val_ratio = val_ratio
        self.target_resolution = target_resolution
        self.seed = seed

    def prepare(self) -> Dict:
        import random
        random.seed(self.seed)

        print(f"[*] Preparing dataset '{self.dataset_id}'...")
        print(f"    Source: {self.input_dir.resolve()}")
        print(f"    Output: {self.output_dir.resolve()}")

        train_dir = self.output_dir / "train"
        val_dir = self.output_dir / "val"
        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)

        image_extensions = {".png", ".jpg", ".jpeg", ".webp"}
        image_files = [p for p in self.input_dir.glob("*") if p.suffix.lower() in image_extensions]

        if not image_files:
            raise FileNotFoundError(f"No image files found in {self.input_dir}")

        # Deterministic shuffle for split
        shuffled = list(sorted(image_files))
        random.shuffle(shuffled)

        num_val = max(1, int(len(shuffled) * self.val_ratio)) if len(shuffled) > 4 else 1
        val_set = set(shuffled[:num_val])

        manifest_items = []

        for idx, src_path in enumerate(shuffled):
            split = "val" if src_path in val_set else "train"
            target_subdir = val_dir if split == "val" else train_dir

            # Load caption
            txt_path = src_path.with_suffix(".txt")
            caption = ""
            if txt_path.exists():
                caption = txt_path.read_text(encoding="utf-8").strip()
            else:
                caption = f"A photo of {src_path.stem.replace('_', ' ')}"

            # Process image
            with Image.open(src_path) as raw_img:
                orig_dim = [raw_img.width, raw_img.height]
                processed_img = smart_resize_and_crop(raw_img, self.target_resolution)

            # Destination filename
            dest_filename = f"{self.dataset_id}_{idx+1:03d}.png"
            dest_img_path = target_subdir / dest_filename
            dest_txt_path = target_subdir / f"{self.dataset_id}_{idx+1:03d}.txt"

            processed_img.save(dest_img_path, format="PNG")
            dest_txt_path.write_text(caption, encoding="utf-8")

            sha = compute_sha256(dest_img_path)

            item_record = {
                "id": f"{self.dataset_id}_{idx+1:03d}",
                "filename": dest_filename,
                "relative_path": f"{split}/{dest_filename}",
                "sha256": sha,
                "source": self.source_description,
                "license": self.license_name,
                "original_dimensions": orig_dim,
                "processed_dimensions": list(self.target_resolution),
                "split": split,
                "caption": caption,
                "caption_words": len(caption.split()),
            }
            manifest_items.append(item_record)

        manifest = {
            "dataset_id": self.dataset_id,
            "version": "1.0.0",
            "source_description": self.source_description,
            "license": self.license_name,
            "target_resolution": list(self.target_resolution),
            "total_items": len(manifest_items),
            "train_count": len([i for i in manifest_items if i["split"] == "train"]),
            "val_count": len([i for i in manifest_items if i["split"] == "val"]),
            "items": manifest_items,
        }

        manifest_path = self.output_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print(f"[+] Dataset prepared successfully!")
        print(f"    Train items: {manifest['train_count']} | Val items: {manifest['val_count']}")
        print(f"    Manifest: {manifest_path.resolve()}")
        return manifest


def main():
    import argparse
    parser = argparse.ArgumentParser(description="SAM Dataset Preparation Tool")
    parser.add_argument("--input", required=True, help="Input directory containing raw images and .txt captions")
    parser.add_argument("--output", required=True, help="Output directory for processed dataset")
    parser.add_argument("--dataset_id", default="sam_pilot_v1", help="Dataset identifier")
    parser.add_argument("--license", default="CC0-1.0", help="License designation")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--res", type=int, default=512, help="Target resolution (square)")

    args = parser.parse_args()
    preparer = DatasetPreparer(
        input_dir=args.input,
        output_dir=args.output,
        dataset_id=args.dataset_id,
        license_name=args.license,
        val_ratio=args.val_ratio,
        target_resolution=(args.res, args.res),
    )
    preparer.prepare()


if __name__ == "__main__":
    main()
