#!/usr/bin/env python3
"""Optimized Spider-Verse CycleGAN training launcher for RTX 3060 (12GB)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    dataroot = ROOT / "datasets" / "spiderverse"
    for folder in ("trainA", "trainB"):
        path = dataroot / folder
        if not path.is_dir() or not any(path.glob("*.*")):
            raise SystemExit(
                f"Missing images in {path}. Prepare trainA (CelebA) and trainB "
                "(movie frames or scripts/generate_spiderverse_trainB.py) first."
            )

    cmd = [
        sys.executable,
        str(ROOT / "train.py"),
        "--dataroot",
        str(dataroot),
        "--name",
        "spiderverse",
        "--model",
        "cycle_gan",
        "--no_dropout",
        "--amp",
        "--batch_size",
        "4",
        "--num_threads",
        "4",
        "--n_epochs",
        "50",
        "--n_epochs_decay",
        "50",
        "--save_epoch_freq",
        "5",
        "--save_latest_freq",
        "2000",
        "--print_freq",
        "50",
        "--display_freq",
        "200",
        "--pool_size",
        "50",
    ]
    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
