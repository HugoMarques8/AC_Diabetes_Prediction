"""Build the preprocessing pipeline that every model uses (Phase 2.2).

It applies the decisions from the EDA (notebook 01, section 1.9):
- drop ``city``;
- numeric features: optional log of fasting blood sugar and HbA1c;
- ordinal features: most-frequent imputation, then integer codes in their
  natural order (Sedentary < Moderate < Active, ...);
- nominal features: most-frequent imputation, then one-hot with k-1 columns
  (the most frequent level is the reference and gets no column);
- optional missing-value indicators (one yes/no column per feature with
  missing values; tested in Phase 5.3);
- optional z-score scaling of all 20 output columns.

The pipeline is a normal sklearn object: put it in front of a classifier and
it is fitted on the training data only (inside each CV fold), so nothing leaks
from validation or test rows.

Usage:
    from src.preprocess import build_preprocessor, make_model_pipeline
    prep = build_preprocessor(scale=True, log_transform=False)
    pipe = make_model_pipeline(SVC(probability=True))   # prep + classifier
    pipe.fit(X_train, y_train)

GenAI disclosure: this module was written with the help of Claude (Anthropic).
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import CATEGORICAL, LOG_FEATURES, NOMINAL_LEVELS, NUMERIC, ORDINAL

# Features with missing values in this dataset (EDA 1.7); used by the optional indicators.
MISSING_FEATURES = ["smoking_status", "alcohol_consumption", "income_bracket"]


def to_object(X: pd.DataFrame) -> pd.DataFrame:
    """Convert the categorical columns to plain Python objects, keeping NaN.

    Parameters
    ----------
    X : pd.DataFrame
        Features as returned by ``load_raw()`` (categoricals as pandas ``category``).

    Returns
    -------
    pd.DataFrame
        A copy in which every column of ``CATEGORICAL`` present in ``X`` has
        dtype ``object``. Other columns are unchanged.

    Notes
    -----
    sklearn's ``SimpleImputer`` cannot fill pandas categoricals (the fill value
    would have to be an existing category of the column), so the conversion is
    needed before imputation.
    """
    return X.astype({c: object for c in CATEGORICAL if c in X.columns})


def log_skewed(X: pd.DataFrame) -> pd.DataFrame:
    """Replace the right-skewed features listed in ``LOG_FEATURES`` by their natural log.

    Parameters
    ----------
    X : pd.DataFrame
        The numeric features, in ``NUMERIC`` order.

    Returns
    -------
    pd.DataFrame
        A copy with ``log(x)`` in the ``LOG_FEATURES`` columns; same column
        names and order, so the output column names do not change.

    Notes
    -----
    Both features are strictly positive (blood sugar >= 60, HbA1c >= 3.5), so
    the log is always defined. The transform has no fitted parameters, so it
    cannot leak information.
    """
    X = X.copy()
    for c in LOG_FEATURES:
        X[c] = np.log(X[c])
    return X


def build_preprocessor(scale: bool = True, log_transform: bool = False,
                       missing_indicators: bool = False) -> Pipeline:
    """Build the unfitted preprocessing pipeline: 17 raw features -> 20 model columns.

    Parameters
    ----------
    scale : bool, default True
        Add a ``StandardScaler`` over all output columns (mean 0, std 1). Needed
        by Minimum Distance, kNN and SVM; harmless for trees.
    log_transform : bool, default False
        Take the log of the features in ``LOG_FEATURES`` (an option to test in
        Phases 3/4; it removes most of their skew).
    missing_indicators : bool, default False
        Add one 0/1 column per feature that has missing values in this dataset
        (``smoking_status``, ``alcohol_consumption``, ``income_bracket``),
        named ``missingindicator_<feature>``: 1 where the value was missing
        before imputation. Tested in Phase 5.3.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps ``to_object`` -> ``columns`` (ColumnTransformer) -> ``scale``.
        Its output is a pandas DataFrame with readable column names, in this
        order: the 9 numeric features, the 3 ordinal codes, then the 8 one-hot
        columns (named ``feature_level``, for example ``gender_Female``);
        with ``missing_indicators``, the 3 indicator columns come last (23
        columns).

    Notes
    -----
    - ``city`` is not listed in the ColumnTransformer, so it is dropped
      (``remainder="drop"``), as decided in EDA 1.9.
    - Numeric features have no missing values in this dataset, so they get no
      imputer; a NaN there would reach the model and raise an error, which is
      the safe failure.
    - One-hot levels are fixed in ``NOMINAL_LEVELS``, so every CV fold produces
      the same 20 columns even if a rare level (gender "Other", 1 %) happens to
      be missing from a training fold. Their first level is dropped (k-1
      coding), which avoids an exactly collinear set of columns, a problem for
      the covariance matrices of LDA and the Bayes classifier.
    - Nothing is fitted here: imputation modes and scaler means are learned
      when the pipeline is fitted, i.e. on training rows only.
    """
    numeric = FunctionTransformer(log_skewed, feature_names_out="one-to-one") if log_transform else "passthrough"
    ordinal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(categories=list(ORDINAL.values()))),
    ])
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(categories=list(NOMINAL_LEVELS.values()), drop="first",
                                 sparse_output=False)),
    ])
    branches = [("num", numeric, NUMERIC),
                ("ord", ordinal, list(ORDINAL)),
                ("nom", nominal, list(NOMINAL_LEVELS))]
    if missing_indicators:
        # features="all": always one column per listed feature, so every fold has the same columns
        branches.append(("miss", MissingIndicator(features="all"), MISSING_FEATURES))
    columns = ColumnTransformer(
        branches,
        remainder="drop",                   # drops city
        verbose_feature_names_out=False,    # "bmi", not "num__bmi"
    )
    prep = Pipeline([
        ("to_object", FunctionTransformer(to_object, feature_names_out="one-to-one")),
        ("columns", columns),
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    return prep.set_output(transform="pandas")


def make_model_pipeline(classifier, scale: bool = True, log_transform: bool = False,
                        extra_steps: list | None = None, missing_indicators: bool = False) -> Pipeline:
    """Chain the preprocessing, optional extra steps and a classifier in one pipeline.

    Parameters
    ----------
    classifier : sklearn estimator
        An unfitted classifier, for example ``KNeighborsClassifier()``.
    scale, log_transform, missing_indicators : bool
        Passed to ``build_preprocessor``.
    extra_steps : list of (str, transformer), optional
        Steps placed between the preprocessing and the classifier, for example
        feature selection or PCA in Phase 3.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps ``prep`` -> extra steps -> ``clf``. Hyperparameters are reached
        with the usual names, for example ``clf__n_neighbors``.

    Notes
    -----
    - Building the whole chain as one object is what guarantees that every
      step is fitted on the training fold only during cross-validation and
      tuning.
    - ``set_output(transform="pandas")`` makes every step pass a DataFrame to
      the next, so selectors keep the column names (needed to see which
      features were kept). Classifiers are not affected.
    """
    steps = [("prep", build_preprocessor(scale=scale, log_transform=log_transform,
                                         missing_indicators=missing_indicators))]
    steps += list(extra_steps or [])
    steps.append(("clf", classifier))
    return Pipeline(steps).set_output(transform="pandas")
