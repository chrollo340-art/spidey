#!/usr/bin/env python3
"""
Rééquilibre trainB/ en subsamplant Miles Morales (garde les scores CLIP les plus élevés).

Usage :
    py scripts/subsample_trainB_miles.py
    py scripts/subsample_trainB_miles.py --keep 325 --dry-run
    py scripts/subsample_trainB_miles.py --assignments datasets/spiderverse/trainB_character_assignments.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = PROJECT_ROOT / "datasets" / "spiderverse" / "trainB"
DEFAULT_EXCESS = PROJECT_ROOT / "datasets" / "spiderverse" / "trainB_miles_excess"
DEFAULT_ASSIGNMENTS = PROJECT_ROOT / "datasets" / "spiderverse" / "trainB_character_assignments.json"

# Réutilise la logique CLIP de analyze_trainB_characters.py
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_trainB_characters import CHARACTER_PROMPTS, analyze, list_images  # noqa: E402


def load_or_compute_assignments(
    input_dir: Path,
    assignments_file: Path,
    batch_size: int,
    model_name: str,
    force_rescore: bool,
) -> list[dict]:
    if assignments_file.exists() and not force_rescore:
        print(f"Chargement des assignations : {assignments_file}")
        return json.loads(assignments_file.read_text(encoding="utf-8"))

    print("Calcul CLIP des assignations par personnage...")
    assignments = analyze(input_dir, batch_size, model_name)
    assignments_file.parent.mkdir(parents=True, exist_ok=True)
    assignments_file.write_text(json.dumps(assignments, indent=2), encoding="utf-8")
    print(f"Assignations sauvegardées : {assignments_file}")
    return assignments


def subsample_miles(
    input_dir: Path,
    excess_dir: Path,
    assignments: list[dict],
    keep: int,
    dry_run: bool,
) -> tuple[int, int]:
    miles = [a for a in assignments if a["character"] == "Miles Morales"]
    miles_sorted = sorted(miles, key=lambda x: -x["score"])

    if keep >= len(miles):
        print(f"Miles Morales : {len(miles)} images — rien à retirer (keep={keep})")
        return len(miles), 0

    keep_set = {a["file"] for a in miles_sorted[:keep]}
    to_move = [a for a in miles_sorted[keep:] if (input_dir / a["file"]).exists()]

    excess_dir.mkdir(parents=True, exist_ok=True)
    moved = 0
    for item in to_move:
        src = input_dir / item["file"]
        dst = excess_dir / item["file"]
        if dst.exists():
            raise FileExistsError(f"Conflit : {dst} existe déjà")
        if not dry_run:
            shutil.move(str(src), str(dst))
        moved += 1

    return len(keep_set), moved


def print_distribution(assignments: list[dict], input_dir: Path, keep: int) -> None:
    """Distribution finale basée sur les fichiers encore présents dans trainB/."""
    remaining_files = {p.name for p in list_images(input_dir)}
    active = [a for a in assignments if a["file"] in remaining_files]
    counts = Counter(a["character"] for a in active)
    total = len(remaining_files)

    print("\n=== Distribution finale trainB/ ===")
    for name in CHARACTER_PROMPTS:
        n = counts.get(name, 0)
        pct = 100.0 * n / total if total else 0
        bar = "█" * int(pct / 2)
        print(f"  {name:20s} : {n:4d}  ({pct:5.1f}%)  {bar}")
    print(f"\n  {'TOTAL':20s} : {total:4d}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Subsample Miles Morales dans trainB/")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--excess", type=Path, default=DEFAULT_EXCESS)
    parser.add_argument(
        "--assignments",
        type=Path,
        default=DEFAULT_ASSIGNMENTS,
        help="JSON des assignations CLIP (recalculé si absent)",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=325,
        help="Nombre de frames Miles à conserver (défaut : 325, cible 300-350)",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--force-rescore", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input.resolve()
    excess_dir = args.excess.resolve()
    assignments_file = args.assignments.resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Dossier introuvable : {input_dir}")

    assignments = load_or_compute_assignments(
        input_dir=input_dir,
        assignments_file=assignments_file,
        batch_size=args.batch_size,
        model_name=args.model,
        force_rescore=args.force_rescore,
    )

    miles_before = sum(1 for a in assignments if a["character"] == "Miles Morales")
    print(f"\nMiles Morales avant : {miles_before}")
    print(f"Cible conservée    : {args.keep}")

    kept, moved = subsample_miles(
        input_dir=input_dir,
        excess_dir=excess_dir,
        assignments=assignments,
        keep=args.keep,
        dry_run=args.dry_run,
    )

    print(f"\nMiles Morales après : {kept}")
    print(f"Déplacées vers {excess_dir.name}/ : {moved}")

    if args.dry_run:
        print("\n[dry-run] Aucun fichier déplacé.")
    else:
        print_distribution(assignments, input_dir, args.keep)


if __name__ == "__main__":
    main()
