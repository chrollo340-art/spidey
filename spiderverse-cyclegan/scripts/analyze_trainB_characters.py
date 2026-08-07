#!/usr/bin/env python3
"""Rapport de diversité des personnages dans trainB/ via CLIP zero-shot."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = PROJECT_ROOT / "datasets" / "spiderverse" / "trainB"

CHARACTER_PROMPTS = {
    "Miles Morales": "Miles Morales Spider-Man",
    "Gwen Stacy": "Gwen Stacy Spider-Woman",
    "Spider-Punk": "Spider-Punk Hobie Brown",
    "Spider-Man 2099": "Spider-Man 2099 Miguel O'Hara",
    "Spider-Man Noir": "Spider-Man Noir",
    "Spider-Man India": "Spider-Man India Pavitr Prabhakar",
}


def list_images(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


@torch.inference_mode()
def encode_text(model: CLIPModel, processor: CLIPProcessor, prompts: list[str], device: str) -> torch.Tensor:
    text_inputs = processor(text=prompts, return_tensors="pt", padding=True).to(device)
    text_outputs = model.text_model(
        input_ids=text_inputs["input_ids"],
        attention_mask=text_inputs.get("attention_mask"),
    )
    pooled = text_outputs.pooler_output
    if pooled is None:
        pooled = text_outputs.last_hidden_state[:, 0, :]
    features = model.text_projection(pooled)
    return features / features.norm(dim=-1, keepdim=True)


@torch.inference_mode()
def encode_images(model: CLIPModel, processor: CLIPProcessor, images: list[Image.Image], device: str) -> torch.Tensor:
    image_inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
    vision_outputs = model.vision_model(pixel_values=image_inputs["pixel_values"])
    pooled = vision_outputs.pooler_output
    if pooled is None:
        pooled = vision_outputs.last_hidden_state[:, 0, :]
    features = model.visual_projection(pooled)
    return features / features.norm(dim=-1, keepdim=True)


def analyze(input_dir: Path, batch_size: int, model_name: str) -> list[dict]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = list(CHARACTER_PROMPTS.keys())
    prompts = list(CHARACTER_PROMPTS.values())

    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()

    text_features = encode_text(model, processor, prompts, device)
    image_paths = list_images(input_dir)
    assignments: list[dict] = []

    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        image_features = encode_images(model, processor, images, device)
        similarities = (image_features @ text_features.T).cpu()

        for path, sim_row in zip(batch_paths, similarities):
            scores = {names[i]: float(sim_row[i]) for i in range(len(names))}
            best = max(scores, key=scores.get)
            assignments.append(
                {
                    "file": path.name,
                    "character": best,
                    "score": scores[best],
                    "scores": scores,
                }
            )

        done = min(start + batch_size, len(image_paths))
        if done % 200 == 0 or done == len(image_paths):
            print(f"  Analysées : {done}/{len(image_paths)}")

    return assignments


def main() -> None:
    parser = argparse.ArgumentParser(description="Rapport diversité personnages trainB/")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model", type=str, default="openai/clip-vit-base-patch32")
    args = parser.parse_args()

    input_dir = args.input.resolve()
    image_paths = list_images(input_dir)
    print(f"Dossier : {input_dir}")
    print(f"Images  : {len(image_paths)}\n")

    if not image_paths:
        return

    print("Prompts par personnage :")
    for name, prompt in CHARACTER_PROMPTS.items():
        print(f"  {name:20s} → \"{prompt}\"")
    print()

    assignments = analyze(input_dir, args.batch_size, args.model)
    counts = Counter(a["character"] for a in assignments)
    total = len(assignments)

    print("\n=== Distribution par personnage ===")
    for name in CHARACTER_PROMPTS:
        n = counts.get(name, 0)
        pct = 100.0 * n / total
        bar = "█" * int(pct / 2)
        print(f"  {name:20s} : {n:4d}  ({pct:5.1f}%)  {bar}")

    print(f"\n  {'TOTAL':20s} : {total:4d}")

    # Top exemples par personnage
    print("\n=== Exemples (score le plus élevé) par personnage ===")
    for name in CHARACTER_PROMPTS:
        top = max(
            (a for a in assignments if a["character"] == name),
            key=lambda x: x["score"],
            default=None,
        )
        if top:
            print(f"  {name:20s} → {top['file']}  (score={top['score']:.4f})")


if __name__ == "__main__":
    main()
