#!/usr/bin/env python3
"""
Generate Spider-Verse style face images for trainB/ when no movie file is available.

Uses the public DreamBooth model:
  https://huggingface.co/nitrosocke/spider-verse-diffusion

Usage:
    py -3.10 scripts/generate_spiderverse_trainB.py
    py -3.10 scripts/generate_spiderverse_trainB.py --count 400 --steps 25
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "spiderverse" / "trainB"
MODEL_ID = "nitrosocke/spider-verse-diffusion"

FACE_PROMPTS = [
    "portrait of a young man, face close-up, spiderverse style",
    "portrait of a young woman, face close-up, spiderverse style",
    "teen boy portrait, comic halftone, spiderverse style",
    "teen girl portrait, bold outlines, spiderverse style",
    "close-up face of a man with expressive eyes, spiderverse style",
    "close-up face of a woman with colorful lighting, spiderverse style",
    "Miles Morales style teen portrait, hoodie, spiderverse style",
    "portrait of a person with freckles, comic book style, spiderverse style",
    "side lighting portrait, graphic novel face, spiderverse style",
    "front-facing portrait, cel shaded face, spiderverse style",
    "close-up of a smiling young adult, spiderverse style",
    "dramatic portrait with neon city bokeh, spiderverse style",
    "portrait of an older man, comic ink lines, spiderverse style",
    "portrait of an older woman, bold colors, spiderverse style",
    "asian teen portrait, face close-up, spiderverse style",
    "black teen portrait, face close-up, spiderverse style",
    "latino teen portrait, face close-up, spiderverse style",
    "close-up face looking at camera, comic dots, spiderverse style",
    "portrait with chromatic aberration, spiderverse style",
    "three-quarter view face portrait, spiderverse style",
]

NEGATIVE = (
    "blurry, low quality, deformed face, extra limbs, watermark, text, logo, "
    "photograph, realistic photo, 3d render, ugly, duplicate"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Spider-Verse style trainB images")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=22)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--clean", action="store_true", help="Remove existing synth_*.jpg first")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to generate trainB in reasonable time")

    from diffusers import StableDiffusionPipeline

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.clean:
        removed = 0
        for path in output_dir.glob("synth_*.jpg"):
            path.unlink()
            removed += 1
        print(f"Removed {removed} existing synth images")

    existing = sorted(output_dir.glob("synth_*.jpg"))
    start_idx = len(existing) + 1
    remaining = max(0, args.count - len(existing))
    if remaining == 0:
        print(f"Already have {len(existing)} images in {output_dir}")
        return

    print(f"Loading {MODEL_ID}...")
    dtype = torch.float16
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype, safety_checker=None)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass

    rng = random.Random(args.seed)
    print(f"Generating {remaining} images → {output_dir} (resume from #{start_idx})")

    made = 0
    idx = start_idx
    while made < remaining:
        n = min(args.batch_size, remaining - made)
        prompts = [rng.choice(FACE_PROMPTS) for _ in range(n)]
        generators = [
            torch.Generator(device="cuda").manual_seed(args.seed + idx + i) for i in range(n)
        ]
        result = pipe(
            prompt=prompts,
            negative_prompt=[NEGATIVE] * n,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            width=args.size,
            height=args.size,
            generator=generators,
        )
        for image in result.images:
            out = output_dir / f"synth_{idx:06d}.jpg"
            image.convert("RGB").save(out, format="JPEG", quality=95)
            idx += 1
            made += 1
        print(f"  {made}/{remaining} new images ({idx - 1} total)")

    print(f"Done: {len(list(output_dir.glob('synth_*.jpg')))} synth images in {output_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted — re-run to resume", file=sys.stderr)
        sys.exit(130)
