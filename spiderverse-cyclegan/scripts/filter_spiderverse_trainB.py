#!/usr/bin/env python3
"""
Post-filtre trainB/ avec CLIP zero-shot pour ne garder que les frames
où un personnage Spider-Verse en costume est clairement visible.

Les images rejetées sont déplacées vers trainB_rejected/ (pas supprimées).

Usage :
    py scripts/filter_spiderverse_trainB.py
    py scripts/filter_spiderverse_trainB.py --threshold 0.24 --dry-run
    py scripts/filter_spiderverse_trainB.py --restore --reuse-scores --threshold 0.26
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = PROJECT_ROOT / "datasets" / "spiderverse" / "trainB"
DEFAULT_REJECTED = PROJECT_ROOT / "datasets" / "spiderverse" / "trainB_rejected"
DEFAULT_SCORES = PROJECT_ROOT / "datasets" / "spiderverse" / "trainB_clip_scores.json"

DEFAULT_PROMPTS = [
    "a person wearing a spider-man costume",
    "a superhero in a colorful spider costume",
    "spider-verse character close up",
]


def list_images(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


@torch.inference_mode()
def encode_text(model: CLIPModel, text_inputs: dict) -> torch.Tensor:
    text_outputs = model.text_model(
        input_ids=text_inputs["input_ids"],
        attention_mask=text_inputs.get("attention_mask"),
    )
    pooled = text_outputs.pooler_output
    if pooled is None:
        pooled = text_outputs.last_hidden_state[:, 0, :]
    return model.text_projection(pooled)


@torch.inference_mode()
def encode_images(model: CLIPModel, image_inputs: dict) -> torch.Tensor:
    vision_outputs = model.vision_model(pixel_values=image_inputs["pixel_values"])
    pooled = vision_outputs.pooler_output
    if pooled is None:
        pooled = vision_outputs.last_hidden_state[:, 0, :]
    return model.visual_projection(pooled)


@torch.inference_mode()
def score_images(
    image_paths: list[Path],
    prompts: list[str],
    model_name: str,
    batch_size: int,
    device: str,
) -> list[dict]:
    print(f"Chargement CLIP : {model_name} ({device})")
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()

    text_inputs = processor(text=prompts, return_tensors="pt", padding=True).to(device)
    text_features = encode_text(model, text_inputs)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    results: list[dict] = []

    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        image_inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
        image_features = encode_images(model, image_inputs)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # Cosinus image ↔ chaque prompt, on garde le max
        similarities = (image_features @ text_features.T).cpu()

        for path, sim_row in zip(batch_paths, similarities):
            per_prompt = {prompt: float(sim_row[i]) for i, prompt in enumerate(prompts)}
            best_prompt = max(per_prompt, key=per_prompt.get)
            results.append(
                {
                    "file": path.name,
                    "score": float(sim_row.max()),
                    "best_prompt": best_prompt,
                    "per_prompt": per_prompt,
                }
            )

        done = min(start + batch_size, len(image_paths))
        if done % 200 == 0 or done == len(image_paths):
            print(f"  Scorées : {done}/{len(image_paths)}")

    return results


def print_score_stats(scores: list[float]) -> None:
    sorted_scores = sorted(scores)
    n = len(sorted_scores)

    def percentile(p: float) -> float:
        idx = int((n - 1) * p)
        return sorted_scores[idx]

    print("\nStatistiques des scores CLIP (cosinus max) :")
    print(f"  min    : {sorted_scores[0]:.4f}")
    print(f"  p25    : {percentile(0.25):.4f}")
    print(f"  médiane: {percentile(0.50):.4f}")
    print(f"  p75    : {percentile(0.75):.4f}")
    print(f"  max    : {sorted_scores[-1]:.4f}")


def restore_rejected(input_dir: Path, rejected_dir: Path, dry_run: bool) -> int:
    """Remet toutes les images de trainB_rejected/ dans trainB/."""
    if not rejected_dir.is_dir():
        print(f"Aucun dossier à restaurer : {rejected_dir}")
        return 0

    restored = 0
    for src in list_images(rejected_dir):
        dst = input_dir / src.name
        if dst.exists():
            raise FileExistsError(
                f"Conflit lors de la restauration : {dst.name} existe déjà dans trainB/"
            )
        if not dry_run:
            shutil.move(str(src), str(dst))
        restored += 1

    print(f"Restauré : {restored} images de {rejected_dir.name}/ → {input_dir.name}/")
    return restored


def apply_filter(
    input_dir: Path,
    rejected_dir: Path,
    results: list[dict],
    threshold: float,
    dry_run: bool,
) -> tuple[int, int]:
    kept = 0
    rejected = 0

    rejected_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)

    for item in results:
        filename = item["file"]
        src_input = input_dir / filename
        src_rejected = rejected_dir / filename

        if item["score"] >= threshold:
            kept += 1
            if src_rejected.exists() and not dry_run:
                shutil.move(str(src_rejected), str(src_input))
        else:
            rejected += 1
            if src_input.exists() and not dry_run:
                shutil.move(str(src_input), str(rejected_dir / filename))

    return kept, rejected


def print_boundary_examples(results: list[dict], threshold: float, count: int = 6) -> None:
    """Affiche des exemples juste au-dessus et en-dessous du seuil."""
    above = sorted(
        [r for r in results if r["score"] >= threshold],
        key=lambda x: x["score"],
    )[:count]
    below = sorted(
        [r for r in results if r["score"] < threshold],
        key=lambda x: -x["score"],
    )[:count]

    print(f"\nExemples JUSTE AU-DESSUS du seuil ({threshold}) :")
    for r in above:
        print(f"  {r['file']}  score={r['score']:.4f}  ← conservé")

    print(f"\nExemples JUSTE EN-DESSOUS du seuil ({threshold}) :")
    for r in below:
        print(f"  {r['file']}  score={r['score']:.4f}  ← rejeté")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filtre trainB/ avec CLIP zero-shot (costumes Spider-Verse visibles)"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Dossier source (défaut : {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--rejected",
        type=Path,
        default=DEFAULT_REJECTED,
        help=f"Dossier des rejetées (défaut : {DEFAULT_REJECTED})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.24,
        help="Seuil cosinus max (défaut : 0.24 — ajuster après inspection)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Taille de batch CLIP (défaut : 32)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="Modèle Hugging Face CLIP",
    )
    parser.add_argument(
        "--scores-file",
        type=Path,
        default=DEFAULT_SCORES,
        help="Fichier JSON des scores (pour réajuster le seuil sans rescorer)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Score et affiche les stats sans déplacer les fichiers",
    )
    parser.add_argument(
        "--reuse-scores",
        action="store_true",
        help="Réutilise un fichier de scores existant (ignore le scoring CLIP)",
    )
    parser.add_argument(
        "--restore",
        action="store_true",
        help="Remet trainB_rejected/ dans trainB/ avant filtrage (utile avec --reuse-scores)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input.resolve()
    rejected_dir = args.rejected.resolve()
    scores_file = args.scores_file.resolve()

    input_dir.mkdir(parents=True, exist_ok=True)

    if args.restore:
        restore_rejected(input_dir, rejected_dir, dry_run=args.dry_run)

    if args.reuse_scores and scores_file.exists():
        print(f"Réutilisation des scores : {scores_file}")
        results = json.loads(scores_file.read_text(encoding="utf-8"))
        total_images = len(results)
    else:
        image_paths = list_images(input_dir)
        if not image_paths:
            print(f"Aucune image dans {input_dir}")
            sys.exit(0)
        total_images = len(image_paths)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Prompts CLIP :")
        for prompt in DEFAULT_PROMPTS:
            print(f"  - {prompt}")
        results = score_images(
            image_paths=image_paths,
            prompts=DEFAULT_PROMPTS,
            model_name=args.model,
            batch_size=args.batch_size,
            device=device,
        )
        if not args.dry_run:
            scores_file.parent.mkdir(parents=True, exist_ok=True)
            scores_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"\nScores sauvegardés : {scores_file}")

    print(f"\nImages totales : {total_images}")
    print(f"Seuil          : {args.threshold}")

    scores = [r["score"] for r in results]
    print_score_stats(scores)

    kept, rejected = apply_filter(
        input_dir=input_dir,
        rejected_dir=rejected_dir,
        results=results,
        threshold=args.threshold,
        dry_run=args.dry_run,
    )

    print(f"\nRésultat (seuil {args.threshold}) :")
    print(f"  Conservées dans trainB/          : {kept}")
    print(f"  Déplacées vers trainB_rejected/  : {rejected}")

    if args.dry_run:
        print("\n[dry-run] Aucun fichier déplacé.")

    print_boundary_examples(results, args.threshold)


if __name__ == "__main__":
    main()
