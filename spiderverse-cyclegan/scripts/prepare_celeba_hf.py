#!/usr/bin/env python3
"""Robust CelebA trainA export via Hugging Face (avoids flaky Google Drive)."""

from __future__ import annotations

import argparse
import random
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image


REPO = "Yuehao/celeba"
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "spiderverse" / "trainA"
DEFAULT_CACHE = PROJECT_ROOT / "datasets" / ".cache" / "celeba" / "celeba"


def ensure_celeba(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    img_dir = cache_dir / "img_align_celeba"
    if img_dir.is_dir() and any(img_dir.glob("*.jpg")):
        return img_dir

    print("Downloading CelebA metadata + images from Hugging Face (~1.5 GB)...")
    for filename in (
        "list_eval_partition.txt",
        "list_attr_celeba.txt",
        "identity_CelebA.txt",
        "list_bbox_celeba.txt",
        "list_landmarks_align_celeba.txt",
    ):
        hf_hub_download(REPO, filename, repo_type="dataset", local_dir=str(cache_dir))

    zip_path = Path(
        hf_hub_download(REPO, "img_align_celeba.zip", repo_type="dataset", local_dir=str(cache_dir))
    )
    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(cache_dir)
    if not img_dir.is_dir():
        raise RuntimeError(f"Expected {img_dir} after extraction")
    return img_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-count", type=int, default=50, help="Also export testA")
    args = parser.parse_args()

    img_dir = ensure_celeba(args.cache.resolve())
    images = sorted(img_dir.glob("*.jpg"))
    if len(images) < args.count + args.test_count:
        raise RuntimeError(f"Only {len(images)} CelebA images available")

    rng = random.Random(args.seed)
    selected = images[:]
    rng.shuffle(selected)
    train_imgs = selected[: args.count]
    test_imgs = selected[args.count : args.count + args.test_count]

    train_out = args.output.resolve()
    test_out = train_out.parent / "testA"
    train_out.mkdir(parents=True, exist_ok=True)
    test_out.mkdir(parents=True, exist_ok=True)

    for i, src in enumerate(train_imgs, 1):
        dst = train_out / f"celeba_{i:06d}.jpg"
        Image.open(src).convert("RGB").save(dst, quality=95)
        if i % 50 == 0 or i == args.count:
            print(f"trainA {i}/{args.count}")

    for i, src in enumerate(test_imgs, 1):
        dst = test_out / f"celeba_test_{i:06d}.jpg"
        Image.open(src).convert("RGB").save(dst, quality=95)
    print(f"testA {args.test_count} images -> {test_out}")
    print(f"Done trainA={args.count} testA={args.test_count}")


if __name__ == "__main__":
    main()
