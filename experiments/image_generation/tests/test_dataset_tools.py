"""
Unit tests for SAM Dataset Processing & Validation Tools
"""

import os
import json
import tempfile
import pytest
from pathlib import Path
from PIL import Image

from experiments.image_generation.dataset_tools.validate_dataset import (
    compute_sha256,
    compute_dhash,
    hamming_distance,
    DatasetValidator,
)
from experiments.image_generation.dataset_tools.prepare_dataset import (
    smart_resize_and_crop,
    DatasetPreparer,
)


def test_sha256_and_dhash():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        img_path = tmp_path / "test.png"

        # Create a solid blue 512x512 image
        img = Image.new("RGB", (512, 512), color=(0, 100, 255))
        img.save(img_path)

        sha = compute_sha256(img_path)
        assert len(sha) == 64
        assert isinstance(sha, str)

        dhash = compute_dhash(img)
        assert isinstance(dhash, int)


def test_smart_resize_and_crop():
    # Test non-square rectangular image
    rect_img = Image.new("RGB", (1000, 500), color=(255, 0, 0))
    cropped = smart_resize_and_crop(rect_img, (512, 512))

    assert cropped.size == (512, 512)
    assert cropped.mode == "RGB"


def test_dataset_validator_clean():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        train_dir = tmp_path / "train"
        train_dir.mkdir()

        # Create 3 valid images with valid captions
        for i in range(3):
            img = Image.new("RGB", (512, 512), color=(i * 40, 50, 100))
            img_file = train_dir / f"img_{i:03d}.png"
            txt_file = train_dir / f"img_{i:03d}.txt"

            img.save(img_file)
            txt_file.write_text(f"high quality visual render of item {i} with soft lighting", encoding="utf-8")

        validator = DatasetValidator(dataset_dir=str(tmp_path), min_resolution=256)
        results = validator.validate()

        assert results["total_images"] == 3
        assert results["valid_images"] == 3
        assert len(results["corrupted_images"]) == 0
        assert len(results["resolution_issues"]) == 0
        assert results["passed"] is True


def test_dataset_validator_corrupt_detection():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        corrupt_file = tmp_path / "corrupt.png"
        corrupt_file.write_bytes(b"NOT_A_VALID_PNG_HEADER_CORRUPTED_BYTES")

        validator = DatasetValidator(dataset_dir=str(tmp_path), min_resolution=256)
        results = validator.validate()

        assert results["total_images"] == 1
        assert len(results["corrupted_images"]) == 1
        assert results["passed"] is False


def test_dataset_validator_near_duplicate_detection():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        # Create identical images
        img1 = Image.new("RGB", (512, 512), color=(200, 100, 50))
        img2 = Image.new("RGB", (512, 512), color=(200, 100, 50))

        img1.save(tmp_path / "img1.png")
        img2.save(tmp_path / "img2.png")

        (tmp_path / "img1.txt").write_text("a warm sunset landscape view", encoding="utf-8")
        (tmp_path / "img2.txt").write_text("a warm sunset landscape view", encoding="utf-8")

        validator = DatasetValidator(dataset_dir=str(tmp_path), min_resolution=256)
        results = validator.validate()

        assert len(results["exact_duplicates"]) == 1
        assert results["passed"] is False
