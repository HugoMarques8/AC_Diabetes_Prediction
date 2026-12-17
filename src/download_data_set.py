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
    """List the CSV files in a folder, so we can tell whether the dataset is there.

    Parameters
    ----------
    directory : pathlib.Path
        The folder to search, normally ``data/raw/``.

    Returns
    -------
    list of pathlib.Path
        The ``*.csv`` files directly inside ``directory``, sorted by name. The list
        is empty if there are none or if the folder does not exist.

    Notes
    -----
    Subfolders are not searched. This matters because kagglehub creates a
    ``.complete/`` marker folder inside ``data/raw/``.
    """
    return sorted(directory.glob("*.csv")) if directory.is_dir() else []


def download_dataset(force: bool = False) -> list[Path]:
    """Download the Kaggle dataset into ``data/raw/``, unless it is already there.

    Parameters
    ----------
    force : bool, default False
        If True, download again even if a CSV already exists in ``data/raw/``.
        The existing files are overwritten.

    Returns
    -------
    list of pathlib.Path
        The CSV files in ``data/raw/`` after the call, either the files already
        there or the freshly downloaded ones.

    Raises
    ------
    RuntimeError
        If the download finishes but no CSV file is found in ``data/raw/``.
    Exception
        Network and Kaggle errors raised by ``kagglehub``, for example when there
        is no internet connection.

    Notes
    -----
    - The function only checks that **some** CSV exists. It does not check its
      contents. ``load_raw()`` in ``src/data.py`` checks the columns.
    - No Kaggle credentials are needed, because the dataset is public.
    - ``output_dir`` makes kagglehub write directly into ``data/raw/`` instead of
      its cache (``~/.cache/kagglehub``). kagglehub also creates a ``.complete/``
      marker folder there, which can be ignored.
    """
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
