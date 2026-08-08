#!/usr/bin/env python3
"""
Bootstrap Spider-Verse CycleGAN dataset without the movie file.

trainA: real face photos (LFW)
trainB: comic/Spider-Verse-inspired stylizations of a disjoint face set

Replace trainB later with frames from scripts/extract_spiderverse_frames.py
for higher fidelity.
"""

from __future__ import annotations

import argparse
import random
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_ROOT = PROJECT_ROOT / "datasets" / "spiderverse"
LFW_URL = "http://vis-www.cs.umass.edu/lfw/lfw.tgz"


def download_lfw(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tgz = cache_dir / "lfw.tgz"
    extract_dir = cache_dir / "lfw"
    if extract_dir.is_dir() and any(extract_dir.rglob("*.jpg")):
        return extract_dir

    print(f"Downloading LFW faces from {LFW_URL} (~170 MB)...")

    def _progress(block, block_size, total):
        if total <= 0:
            return
        done = block * block_size
        pct = min(100.0, 100.0 * done / total)
        mb = done / (1024 * 1024)
        print(f"\r  {pct:5.1f}%  {mb:6.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(LFW_URL, tgz, reporthook=_progress)
    print("\nExtracting...")
    with tarfile.open(tgz, "r:gz") as tar:
        tar.extractall(cache_dir)
    if not extract_dir.is_dir():
        raise RuntimeError("LFW extraction failed")
    return extract_dir


def spiderverse_stylize(img: Image.Image) -> Image.Image:
    """Approximate Into the Spider-Verse look with classical filters."""
    img = img.convert("RGB").resize((256, 256), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32)

    # Teal/magenta grade + contrast punch
    arr[..., 0] = np.clip(arr[..., 0] * 1.15 + 12, 0, 255)  # red pop
    arr[..., 1] = np.clip(arr[..., 1] * 0.92, 0, 255)
    arr[..., 2] = np.clip(arr[..., 2] * 1.20 + 18, 0, 255)  # blue/cyan

    # Posterize-ish quantization
    levels = 12.0
    arr = np.round(arr / 255.0 * (levels - 1)) / (levels - 1) * 255.0
    base = Image.fromarray(arr.astype(np.uint8))

    soft = base.filter(ImageFilter.MedianFilter(size=3))
    soft = soft.filter(ImageFilter.SMOOTH_MORE)
    edges = ImageOps.autocontrast(base.convert("L").filter(ImageFilter.FIND_EDGES))
    edges = edges.point(lambda p: 255 if p > 40 else 0).convert("RGB")

    # Blend soft color with ink edges
    out = Image.blend(soft, ImageChops_subtract_safe(soft, edges), 0.35)
    out = ImageEnhance.Color(out).enhance(1.45)
    out = ImageEnhance.Contrast(out).enhance(1.35)
    out = ImageEnhance.Sharpness(out).enhance(1.8)

    # Light halftone dots in shadows
    out_arr = np.asarray(out).astype(np.float32)
    yy, xx = np.mgrid[0:256, 0:256]
    dots = ((xx % 4 == 0) & (yy % 4 == 0)).astype(np.float32)
    luma = out_arr.mean(axis=2)
    mask = (luma < 90).astype(np.float32)[..., None]
    out_arr = out_arr * (1.0 - 0.25 * dots[..., None] * mask)
    return Image.fromarray(np.clip(out_arr, 0, 255).astype(np.uint8))


def ImageChops_subtract_safe(a: Image.Image, b: Image.Image) -> Image.Image:
    aa = np.asarray(a).astype(np.int16)
    bb = np.asarray(b).astype(np.int16)
    return Image.fromarray(np.clip(aa - bb, 0, 255).astype(np.uint8))


def export_split(paths: list[Path], out_dir: Path, prefix: str, stylize: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(paths, 1):
        img = Image.open(src).convert("RGB")
        if stylize:
            img = spiderverse_stylize(img)
        else:
            img = img.resize((256, 256), Image.BICUBIC)
        img.save(out_dir / f"{prefix}_{i:06d}.jpg", quality=95)
        if i % 50 == 0 or i == len(paths):
            print(f"  {out_dir.name}: {i}/{len(paths)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "datasets" / ".cache" / "lfw")
    parser.add_argument("--train-count", type=int, default=500)
    parser.add_argument("--test-count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    lfw_dir = download_lfw(args.cache.resolve())
    images = sorted(lfw_dir.rglob("*.jpg"))
    need = args.train_count * 2 + args.test_count * 2
    if len(images) < need:
        raise RuntimeError(f"Need {need} images, found {len(images)}")

    rng = random.Random(args.seed)
    rng.shuffle(images)

    train_a = images[: args.train_count]
    train_b_src = images[args.train_count : args.train_count * 2]
    test_a = images[args.train_count * 2 : args.train_count * 2 + args.test_count]
    test_b_src = images[args.train_count * 2 + args.test_count : need]

    root = args.root.resolve()
    print(f"Exporting dataset to {root}")
    export_split(train_a, root / "trainA", "face", stylize=False)
    export_split(train_b_src, root / "trainB", "style", stylize=True)
    export_split(test_a, root / "testA", "face", stylize=False)
    export_split(test_b_src, root / "testB", "style", stylize=True)
    print("Bootstrap dataset ready.")


if __name__ == "__main__":
    main()
