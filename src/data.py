"""Load the raw dataset with the correct column types.

Usage:
    from src.data import load_raw, split_xy
    df = load_raw()          # 15000 rows: 17 features + target, patient_id dropped
    X, y = split_xy(df)

GenAI disclosure: this module was written with the help of Claude (Anthropic).
"""

import pandas as pd

from .config import CLASS_ORDER, DROP, FEATURES, NOMINAL, ORDINAL, RAW_CSV, TARGET


def _to_category(s: pd.Series, levels: list[str] | None, ordered: bool) -> pd.Series:
    """Convert a column to a pandas categorical type, and check that no value is lost.

    Parameters
    ----------
    s : pd.Series
        The column to convert, for example ``df["income_bracket"]``. Missing values (NaN) are allowed.
    levels : list of str or None
        The allowed levels, in order from lowest to highest when ``ordered=True``.
        With ``None``, the levels are taken from the data and sorted alphabetically.
    ordered : bool
        True for ordinal features and the target, so that comparisons such as
        ``Low < High`` and sorting follow the level order. False for nominal features.

    Returns
    -------
    pd.Series
        The same values with dtype ``category``. The name and index are unchanged.

    Raises
    ------
    ValueError
        If ``s`` contains a value that is not in ``levels``. The message lists the unknown values.

    Notes
    -----
    When pandas casts to a categorical type with fixed levels, it **silently turns
    unknown values into NaN**. A typo or an unexpected label would then look like a
    missing value. The function compares the NaN count before and after the cast
    to catch this.
    """
    dtype = pd.CategoricalDtype(levels, ordered=ordered) if levels is not None else "category"
    out = s.astype(dtype)
    if out.isna().sum() != s.isna().sum():
        unknown = sorted(set(s.dropna()) - set(levels or []))
        raise ValueError(f"Column '{s.name}' has values outside {levels}: {unknown}")
    return out


def load_raw() -> pd.DataFrame:
    """Load the raw dataset from ``data/raw/diabetes_risk.csv`` with the correct column types.

    Parameters
    ----------
    None
        The file path comes from ``RAW_CSV`` in ``src/config.py``.

    Returns
    -------
    pd.DataFrame
        15000 rows. The columns are the 17 features followed by the target, in the
        order of ``FEATURES + [TARGET]``:

        - numeric features: int or float, as read from the CSV;
        - nominal features: unordered ``category``;
        - ordinal features: ordered ``category``, with levels from ``ORDINAL``;
        - target ``diabetes_risk``: ordered ``category``, Low < Moderate < High.

        The ``patient_id`` column (in ``DROP``) is removed.

    Raises
    ------
    FileNotFoundError
        If the CSV is not there. Run ``python src/download_data_set.py`` first.
    ValueError
        If the CSV does not have exactly the expected columns, or a categorical
        column has a label outside its expected levels (see ``_to_category``).

    Notes
    -----
    Missing values are **kept as NaN** on purpose. Imputation must be fitted on the
    training data only, so it belongs in the model pipeline (Phase 2), not here.
    Doing it here would leak information from the test set.
    """
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"{RAW_CSV} not found. Run `python src/download_data_set.py` first.")

    df = pd.read_csv(RAW_CSV).drop(columns=DROP)

    expected = set(FEATURES) | {TARGET}
    if set(df.columns) != expected:
        raise ValueError(
            f"Unexpected columns. Missing: {sorted(expected - set(df.columns))}, "
            f"extra: {sorted(set(df.columns) - expected)}"
        )

    for col in NOMINAL:
        df[col] = _to_category(df[col], levels=None, ordered=False)
    for col, levels in ORDINAL.items():
        df[col] = _to_category(df[col], levels=levels, ordered=True)
    df[TARGET] = _to_category(df[TARGET], levels=CLASS_ORDER, ordered=True)

    return df[FEATURES + [TARGET]]


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into the feature matrix X and the target vector y.

    Parameters
    ----------
    df : pd.DataFrame
        A DataFrame with every column in ``FEATURES`` plus ``TARGET``, usually the
        output of ``load_raw()``.

    Returns
    -------
    X : pd.DataFrame
        The 17 feature columns, in ``FEATURES`` order.
    y : pd.Series
        The ``diabetes_risk`` column (ordered categorical).

    Raises
    ------
    KeyError
        If a feature column or the target is missing from ``df``.

    Notes
    -----
    Columns are selected by name, so any extra columns in ``df`` are ignored.
    """
    return df[FEATURES], df[TARGET]
