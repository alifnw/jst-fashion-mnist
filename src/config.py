"""Project-wide constants and environment-aware path resolution."""

import sys
from pathlib import Path

SEED = 42
IN_COLAB = "google.colab" in sys.modules

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def resolve_data_dir() -> Path:
    """Locate train.csv, test.csv, and sample_submission.csv across Local, Colab, and Kaggle."""
    candidates = [
        Path("data/raw"),
        Path("../data/raw"),
        Path("data"),
        Path("../data"),
        Path("."),
        Path("/content/data/raw"),
        Path("/content/data"),
        Path("/content"),
        Path("/kaggle/input/jst-2026-genap"),
    ]
    drive_root = Path("/content/drive/MyDrive")
    if IN_COLAB and drive_root.exists():
        candidates.append(drive_root)
        for p in drive_root.iterdir():
            if p.is_dir():
                candidates.extend([p, p / "data", p / "data/raw"])

    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        candidates.extend([p for p in kaggle_root.iterdir() if p.is_dir()])

    for p in candidates:
        if (p / "train.csv").exists() and (p / "test.csv").exists() and (p / "sample_submission.csv").exists():
            return p

    raise FileNotFoundError("Could not locate train.csv, test.csv, and sample_submission.csv.")


def resolve_output_dir() -> Path:
    """Resolve the output directory for generated submission CSV files."""
    if IN_COLAB and Path("/content").exists():
        return Path("/content")
    if Path("submissions").exists():
        return Path("submissions")
    if Path("../submissions").exists():
        return Path("../submissions")
    return Path(".")
