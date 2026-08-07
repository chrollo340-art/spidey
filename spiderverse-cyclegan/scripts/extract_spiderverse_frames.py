#!/usr/bin/env python3
"""
Extrait des frames d'une vidéo Spider-Verse vers trainB/ avec ffmpeg.

- 1 frame toutes les N secondes (défaut : 2.5 s, configurable 2–3 s)
- Recadrage centré carré + redimensionnement (min 256 px)
- Filtrage des frames trop sombres ou floues
- Export en .jpg

Usage :
    py scripts/extract_spiderverse_frames.py
    py scripts/extract_spiderverse_frames.py --video videos/spiderman.mp4 --interval 2.5

Dépose ta vidéo ici avant de lancer :
    spiderverse-cyclegan/videos/spiderman.mp4
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import laplace


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_VIDEO = PROJECT_ROOT / "videos" / "spiderman.mp4"
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "spiderverse" / "trainB"


def check_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg introuvable. Installe-le puis ajoute-le au PATH :\n"
            "  https://www.gyan.dev/ffmpeg/builds/  (Windows)\n"
            "  ou : winget install Gyan.FFmpeg"
        )
    return ffmpeg


def get_video_duration(ffmpeg: str, video_path: Path) -> float:
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-f",
        "null",
        "-",
    ]
    # ffmpeg affiche la durée sur stderr ; ffprobe est plus propre
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(result.stdout)
        return float(data["format"]["duration"])

    raise RuntimeError("ffprobe introuvable — installe ffmpeg complet (inclut ffprobe).")


def extract_raw_frames(
    ffmpeg: str,
    video_path: Path,
    tmp_dir: Path,
    interval_sec: float,
) -> list[Path]:
    """Extrait des frames espacées de interval_sec secondes via ffmpeg fps filter."""
    output_pattern = tmp_dir / "frame_%06d.jpg"
    fps_value = 1.0 / interval_sec

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps_value:.6f}",
        "-q:v",
        "2",
        str(output_pattern),
    ]
    subprocess.run(cmd, check=True)

    frames = sorted(tmp_dir.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError("Aucune frame extraite — vérifie le fichier vidéo.")
    return frames


def center_crop_square(image: Image.Image) -> Image.Image:
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def resize_min_square(image: Image.Image, min_size: int) -> Image.Image:
    if min(image.size) >= min_size:
        return image
    return image.resize((min_size, min_size), Image.Resampling.LANCZOS)


def frame_metrics(image: Image.Image) -> tuple[float, float]:
    """Retourne (luminosité moyenne, variance Laplacien) sur une image carrée RGB."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    brightness = float(gray.mean())
    sharpness = float(laplace(gray).var())
    return brightness, sharpness


def is_good_frame(
    image: Image.Image,
    min_brightness: float,
    min_sharpness: float,
) -> tuple[bool, float, float]:
    brightness, sharpness = frame_metrics(image)
    ok = brightness >= min_brightness and sharpness >= min_sharpness
    return ok, brightness, sharpness


def process_frames(
    raw_frames: list[Path],
    output_dir: Path,
    min_size: int,
    min_brightness: float,
    min_sharpness: float,
    clean: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if clean:
        removed = 0
        for path in output_dir.glob("spiderverse_*.jpg"):
            path.unlink()
            removed += 1
        if removed:
            print(f"Supprimé {removed} anciennes images dans {output_dir}")

    kept = 0
    skipped_dark = 0
    skipped_blur = 0

    for raw_path in raw_frames:
        image = Image.open(raw_path).convert("RGB")
        image = center_crop_square(image)
        image = resize_min_square(image, min_size)

        ok, brightness, sharpness = is_good_frame(image, min_brightness, min_sharpness)
        if not ok:
            if brightness < min_brightness:
                skipped_dark += 1
            elif sharpness < min_sharpness:
                skipped_blur += 1
            continue

        kept += 1
        out_path = output_dir / f"spiderverse_{kept:06d}.jpg"
        image.save(out_path, format="JPEG", quality=95)

        if kept % 25 == 0:
            print(f"  {kept} frames conservées (dernière : L={brightness:.0f}, netteté={sharpness:.0f})")

    print(f"\nRésumé :")
    print(f"  Frames extraites (brut) : {len(raw_frames)}")
    print(f"  Conservées            : {kept}")
    print(f"  Rejetées (sombres)    : {skipped_dark}")
    print(f"  Rejetées (floues)     : {skipped_blur}")
    print(f"  Dossier               : {output_dir}")

    if kept == 0:
        raise RuntimeError(
            "Aucune frame conservée. Essaie d'abaisser --min-brightness ou --min-sharpness."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extrait des frames Spider-Verse depuis une vidéo vers trainB/"
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=DEFAULT_VIDEO,
        help=f"Chemin de la vidéo source (défaut : {DEFAULT_VIDEO})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Dossier de destination (défaut : {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.5,
        help="Intervalle entre frames en secondes (défaut : 2.5, recommandé : 2–3)",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=256,
        help="Taille minimale du carré de sortie en pixels (défaut : 256)",
    )
    parser.add_argument(
        "--min-brightness",
        type=float,
        default=35.0,
        help="Luminosité moyenne minimale 0–255 (défaut : 35)",
    )
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=80.0,
        help="Variance Laplacien minimale — plus haut = plus net (défaut : 80)",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Supprime les spiderverse_*.jpg existants dans trainB/ avant export",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = args.video.resolve()
    output_dir = args.output.resolve()

    if not video_path.exists():
        raise FileNotFoundError(
            f"Vidéo introuvable : {video_path}\n\n"
            "Dépose ton fichier ici avant de lancer le script :\n"
            f"  {DEFAULT_VIDEO}\n"
            "Puis relance :\n"
            f"  py scripts/extract_spiderverse_frames.py --video {DEFAULT_VIDEO}"
        )

    if args.interval <= 0:
        raise ValueError("--interval doit être > 0")

    ffmpeg = check_ffmpeg()
    duration = get_video_duration(ffmpeg, video_path)
    expected_frames = int(duration / args.interval)

    print(f"Vidéo    : {video_path}")
    print(f"Durée    : {duration:.1f} s")
    print(f"Interval : {args.interval} s (~{expected_frames} frames brutes attendues)")
    print(f"Sortie   : {output_dir}\n")

    with tempfile.TemporaryDirectory(prefix="spiderverse_frames_") as tmp:
        tmp_dir = Path(tmp)
        print("Extraction ffmpeg...")
        raw_frames = extract_raw_frames(ffmpeg, video_path, tmp_dir, args.interval)
        print(f"  {len(raw_frames)} frames extraites\n")

        print("Filtrage + recadrage + export...")
        process_frames(
            raw_frames=raw_frames,
            output_dir=output_dir,
            min_size=args.min_size,
            min_brightness=args.min_brightness,
            min_sharpness=args.min_sharpness,
            clean=args.clean,
        )


if __name__ == "__main__":
    main()
