"""Create and load the fixed hold-out test set (Phase 2).

The hold-out set is a stratified 20 % of the rows, chosen once with ``SEED`` and
saved to ``data/splits/holdout.csv``. Every notebook loads the same split from
that file, so the test rows never change and are used only once, at the end
(Phase 5). The other 80 % is the development set, used for cross-validation.

Usage:
    python -m src.split                # create data/splits/holdout.csv (once)

    from src.data import load_raw
    from src.split import load_holdout
    dev, test = load_holdout(load_raw())

GenAI disclosure: this module was written with the help of Claude (Anthropic).
"""

import argparse

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import HOLDOUT_CSV, SEED, TARGET, TEST_SIZE


def make_holdout(df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED,
                 overwrite: bool = False) -> pd.DataFrame:
    """Choose the stratified hold-out test rows and save them to ``HOLDOUT_CSV``.

    Parameters
    ----------
    df : pd.DataFrame
        The full dataset from ``load_raw()`` (default RangeIndex 0..n-1).
    test_size : float, default TEST_SIZE (0.2)
        Share of rows that go to the test set.
    seed : int, default SEED
        Random state of the split, so the same rows are chosen every time.
    overwrite : bool, default False
        Replace an existing split file. Leave False: the test set must stay fixed.

    Returns
    -------
    pd.DataFrame
        One row per test patient, with columns ``row`` (position in ``df``) and
        the target label, exactly as written to the file.

    Raises
    ------
    FileExistsError
        If ``HOLDOUT_CSV`` exists and ``overwrite`` is False.

    Notes
    -----
    The split is stratified on the target, so both parts keep the 60/25/15 class
    mix. The label is saved next to each row number so ``load_holdout`` can check
    that the file still matches the data (for example after a re-download).
    """
    if HOLDOUT_CSV.exists() and not overwrite:
        raise FileExistsError(f"{HOLDOUT_CSV} already exists; pass overwrite=True to replace it.")
    _, test_rows = train_test_split(df.index, test_size=test_size,
                                    stratify=df[TARGET], random_state=seed)
    out = pd.DataFrame({"row": sorted(test_rows)})
    out[TARGET] = df.loc[out["row"], TARGET].astype(str).to_numpy()
    HOLDOUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(HOLDOUT_CSV, index=False)
    return out


def load_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the dataset into the development set and the saved hold-out test set.

    Parameters
    ----------
    df : pd.DataFrame
        The full dataset from ``load_raw()``.

    Returns
    -------
    dev : pd.DataFrame
        The rows not in the test set (80 %), with their original index.
    test : pd.DataFrame
        The hold-out rows (20 %), with their original index.

    Raises
    ------
    FileNotFoundError
        If the split file does not exist. Run ``python -m src.split`` first.
    ValueError
        If a saved row is outside ``df`` or its saved label differs from the
        label in ``df``, meaning the data changed since the split was made.

    Notes
    -----
    Keeping the original index lets every later result be traced back to the
    patient's row in the CSV.
    """
    if not HOLDOUT_CSV.exists():
        raise FileNotFoundError(f"{HOLDOUT_CSV} not found. Run `python -m src.split` first.")
    saved = pd.read_csv(HOLDOUT_CSV)
    rows = saved["row"].to_numpy()
    if rows.max() >= len(df) or rows.min() < 0:
        raise ValueError("The split file refers to rows that are not in the data.")
    if (df.loc[rows, TARGET].astype(str).to_numpy() != saved[TARGET].to_numpy()).any():
        raise ValueError("Saved labels differ from the data: the dataset changed after the split.")
    is_test = df.index.isin(rows)
    return df[~is_test], df[is_test]


def main() -> None:
    """Command-line entry point: create the hold-out split file.

    Returns
    -------
    None

    Notes
    -----
    If the split file already exists, it prints a message and leaves the file
    alone. ``--overwrite`` replaces an existing split. Only use it if you know the
    test set has not been used yet.
    """
    from .data import load_raw   # imported here so the module imports stay light

    parser = argparse.ArgumentParser(description="Create the stratified hold-out test split.")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing split file")
    args = parser.parse_args()
    if HOLDOUT_CSV.exists() and not args.overwrite:
        print(f"{HOLDOUT_CSV} already exists; nothing to do (use --overwrite to replace it).")
        return
    out = make_holdout(load_raw(), overwrite=args.overwrite)
    print(f"Saved {len(out)} test rows to {HOLDOUT_CSV}")


if __name__ == "__main__":
    main()
