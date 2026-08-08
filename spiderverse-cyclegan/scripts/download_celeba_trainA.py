#!/usr/bin/env python3
"""
Télécharge un sous-ensemble du dataset CelebA et l'exporte dans trainA/.

Méthode : torchvision.datasets.CelebA (source officielle via Google Drive).
Note : le premier lancement télécharge ~1,4 Go (archive complète), puis exporte
seulement les N images demandées (défaut : 500).

Usage :
    py scripts/download_celeba_trainA.py
    py scripts/download_celeba_trainA.py --count 500 --seed 42
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import zipfile

from PIL import Image
from torchvision.datasets import CelebA


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "spiderverse" / "trainA"
DEFAULT_CACHE = PROJECT_ROOT / "datasets" / ".cache" / "celeba"
CELEBA_HF_REPO = "Yuehao/celeba"


def ensure_package(package: str, pip_name: str | None = None) -> None:
    pip_name = pip_name or package
    try:
        __import__(package)
    except ImportError:
        print(f"Installation de {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])


def celeba_is_ready(cache_dir: Path) -> bool:
    celeba_root = cache_dir / "celeba"
    return (celeba_root / "img_align_celeba").is_dir() and (
        celeba_root / "list_eval_partition.txt"
    ).exists()


def download_celeba_from_huggingface(cache_dir: Path) -> None:
    """Fallback quand Google Drive est saturé (erreur gdown fréquente)."""
    ensure_package("huggingface_hub")
    from huggingface_hub import hf_hub_download

    celeba_root = cache_dir / "celeba"
    celeba_root.mkdir(parents=True, exist_ok=True)

    print("Téléchargement CelebA via Hugging Face (miroir Yuehao/celeba)...")
    print("  ~1,5 Go — peut prendre 10–30 min selon la connexion")

    metadata_files = [
        "list_eval_partition.txt",
        "list_attr_celeba.txt",
        "identity_CelebA.txt",
        "list_bbox_celeba.txt",
        "list_landmarks_align_celeba.txt",
    ]
    for filename in metadata_files:
        target = celeba_root / filename
        if not target.exists():
            hf_hub_download(
                repo_id=CELEBA_HF_REPO,
                repo_type="dataset",
                filename=filename,
                local_dir=str(celeba_root),
            )

    zip_path = celeba_root / "img_align_celeba.zip"
    if not (celeba_root / "img_align_celeba").is_dir():
        if not zip_path.exists():
            hf_hub_download(
                repo_id=CELEBA_HF_REPO,
                repo_type="dataset",
                filename="img_align_celeba.zip",
                local_dir=str(celeba_root),
            )
        print("Extraction de img_align_celeba.zip...")
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(celeba_root)


def load_celeba_dataset(cache_dir: Path, split: str) -> CelebA:
    if not celeba_is_ready(cache_dir):
        try:
            ensure_package("gdown")
            print("Tentative via Google Drive (torchvision)...")
            CelebA(
                root=str(cache_dir),
                split=split,
                target_type="attr",
                download=True,
                transform=None,
            )
        except Exception as exc:
            print(f"Échec Google Drive : {exc}")

        if not celeba_is_ready(cache_dir):
            download_celeba_from_huggingface(cache_dir)

    return CelebA(
        root=str(cache_dir),
        split=split,
        target_type="attr",
        download=False,
        transform=None,
    )


def export_celeba_subset(
    output_dir: Path,
    cache_dir: Path,
    count: int,
    seed: int,
    split: str,
    clean: bool,
) -> None:
    if count <= 0:
        raise ValueError("--count doit être > 0")

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if clean:
        removed = 0
        for path in output_dir.glob("celeba_*.jpg"):
            path.unlink()
            removed += 1
        if removed:
            print(f"Supprimé {removed} anciennes images dans {output_dir}")

    print("Téléchargement / chargement de CelebA (peut prendre 10–30 min la 1re fois)...")
    print(f"  Cache  : {cache_dir}")
    print(f"  Split  : {split}")
    print(f"  Export : {count} images -> {output_dir}")

    dataset = load_celeba_dataset(cache_dir, split)

    if len(dataset) < count:
        raise RuntimeError(
            f"Le split '{split}' ne contient que {len(dataset)} images, "
            f"impossible d'en exporter {count}."
        )

    # Sélection reproductible sans parcourir tout le dataset inutilement
    import random

    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    selected = sorted(indices[:count])

    for i, idx in enumerate(selected, start=1):
        image, _ = dataset[idx]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        out_path = output_dir / f"celeba_{i:06d}.jpg"
        image.convert("RGB").save(out_path, format="JPEG", quality=95)

        if i % 50 == 0 or i == count:
            print(f"  {i}/{count} images exportées")

    print(f"\nTerminé : {count} visages dans {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exporte un sous-ensemble CelebA vers datasets/spiderverse/trainA/"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Dossier de destination (défaut : {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE,
        help=f"Cache de téléchargement CelebA (défaut : {DEFAULT_CACHE})",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=500,
        help="Nombre d'images à exporter (défaut : 500)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Graine aléatoire pour la sélection (défaut : 42)",
    )
    parser.add_argument(
        "--split",
        choices=("train", "valid", "test", "all"),
        default="train",
        help="Partition CelebA à utiliser (défaut : train)",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Supprime les celeba_*.jpg existants dans trainA/ avant export",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_celeba_subset(
        output_dir=args.output.resolve(),
        cache_dir=args.cache.resolve(),
        count=args.count,
        seed=args.seed,
        split=args.split,
        clean=args.clean,
    )


if __name__ == "__main__":
    main()
