#!/usr/bin/env python3
"""Build a bootstrap spiderverse dataset from Olivetti faces (no large downloads)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.datasets import fetch_olivetti_faces


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_ROOT = PROJECT_ROOT / "datasets" / "spiderverse"


def to_rgb_face(gray: np.ndarray, size: int = 256) -> Image.Image:
    g = (np.clip(gray, 0, 1) * 255).astype(np.uint8)
    img = Image.fromarray(g, mode="L").convert("RGB")
    return img.resize((size, size), Image.BICUBIC)


def spiderverse_stylize(img: Image.Image) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    arr[..., 0] = np.clip(arr[..., 0] * 1.18 + 14, 0, 255)
    arr[..., 1] = np.clip(arr[..., 1] * 0.90, 0, 255)
    arr[..., 2] = np.clip(arr[..., 2] * 1.22 + 20, 0, 255)
    levels = 12.0
    arr = np.round(arr / 255.0 * (levels - 1)) / (levels - 1) * 255.0
    base = Image.fromarray(arr.astype(np.uint8))
    soft = base.filter(ImageFilter.MedianFilter(size=3)).filter(ImageFilter.SMOOTH_MORE)
    edges = ImageOps.autocontrast(base.convert("L").filter(ImageFilter.FIND_EDGES))
    edges = edges.point(lambda p: 255 if p > 36 else 0)
    edge_rgb = np.asarray(edges.convert("RGB")).astype(np.int16)
    soft_arr = np.asarray(soft).astype(np.int16)
    inked = Image.fromarray(np.clip(soft_arr - edge_rgb * 0.55, 0, 255).astype(np.uint8))
    out = Image.blend(soft, inked, 0.45)
    out = ImageEnhance.Color(out).enhance(1.5)
    out = ImageEnhance.Contrast(out).enhance(1.4)
    out = ImageEnhance.Sharpness(out).enhance(1.7)
    out_arr = np.asarray(out).astype(np.float32)
    yy, xx = np.mgrid[0 : out_arr.shape[0], 0 : out_arr.shape[1]]
    dots = ((xx % 4 == 0) & (yy % 4 == 0)).astype(np.float32)
    luma = out_arr.mean(axis=2)
    mask = (luma < 95).astype(np.float32)[..., None]
    out_arr = out_arr * (1.0 - 0.28 * dots[..., None] * mask)
    return Image.fromarray(np.clip(out_arr, 0, 255).astype(np.uint8))


def augment(img: Image.Image, kind: int) -> Image.Image:
    if kind == 1:
        return ImageOps.mirror(img)
    if kind == 2:
        return img.rotate(8, resample=Image.BICUBIC, fillcolor=(20, 20, 20))
    if kind == 3:
        return img.rotate(-8, resample=Image.BICUBIC, fillcolor=(20, 20, 20))
    if kind == 4:
        return ImageEnhance.Brightness(img).enhance(1.15)
    if kind == 5:
        return ImageEnhance.Brightness(img).enhance(0.85)
    return img


def save_split(images: list[Image.Image], out_dir: Path, prefix: str, stylize: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(images, 1):
        out = spiderverse_stylize(img) if stylize else img
        out.save(out_dir / f"{prefix}_{i:06d}.jpg", quality=95)
    print(f"{out_dir.name}: {len(images)} images")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    data = fetch_olivetti_faces(shuffle=True, random_state=42)
    faces = [to_rgb_face(im, args.size) for im in data.images]

    # Expand with light augmentations to ~800 unique-looking samples
    pool: list[Image.Image] = []
    for img in faces:
        pool.append(img)
        for k in (1, 2, 4):
            pool.append(augment(img, k))

    rng = np.random.default_rng(42)
    order = rng.permutation(len(pool))
    ordered = [pool[i] for i in order]

    train_a = ordered[:500]
    train_b = ordered[500:1000]
    test_a = ordered[1000:1050]
    test_b = ordered[1050:1100]

    root = args.root.resolve()
    print(f"Writing dataset to {root}")
    save_split(train_a, root / "trainA", "face", stylize=False)
    save_split(train_b, root / "trainB", "style", stylize=True)
    save_split(test_a, root / "testA", "face", stylize=False)
    save_split(test_b, root / "testB", "style", stylize=True)
    print("Ready. Swap trainB for real Spider-Verse frames when available.")


if __name__ == "__main__":
    main()
