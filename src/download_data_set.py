"""Download the Kaggle diabetes-risk dataset into data/raw/, unless it is already there.

Usage:
    python src/download_data_set.py           # download only if data/raw/ has no CSV
    python src/download_data_set.py --force   # download again and overwrite

GenAI disclosure: this script was written with the help of Claude (Anthropic).
"""

import argparse
from pathlib import Path

import kagglehub

DATASET_HANDLE = "mansiaggarwal88/diabetes-risk-prediction"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def find_dataset_files(directory: Path) -> list[Path]:
    """Return the CSV files in `directory` (empty if it does not exist)."""
    return sorted(directory.glob("*.csv")) if directory.is_dir() else []


def download_dataset(force: bool = False) -> list[Path]:
    existing = find_dataset_files(RAW_DIR)
    if existing and not force:
        print(f"Dataset already present in {RAW_DIR}:")
        for f in existing:
            print(f"  {f.name}")
        return existing

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading '{DATASET_HANDLE}' into {RAW_DIR} ...")
    kagglehub.dataset_download(DATASET_HANDLE, output_dir=str(RAW_DIR), force_download=force)

    files = find_dataset_files(RAW_DIR)
    if not files:
        raise RuntimeError(f"Download finished but no CSV file was found in {RAW_DIR}")
    print("Downloaded:")
    for f in files:
        print(f"  {f.name} ({f.stat().st_size / 1024:.1f} KiB)")
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download again even if the CSV already exists")
    args = parser.parse_args()
    download_dataset(force=args.force)
