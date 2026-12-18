"""Feature ranking, selection and reduction steps (Phase 3).

The ranking scores are computed on the 20 model columns that
``build_preprocessor`` outputs. Every selector is an sklearn step, so it can go
between preprocessing and classifier and is **re-fitted inside each training
fold**: the validation rows never influence which features are kept.

Usage:
    from src.features import kruskal_scores, auc_scores, SelectTopK
    from src.preprocess import make_model_pipeline
    pipe = make_model_pipeline(LinearDiscriminantAnalysis(),
                               extra_steps=[("select", SelectTopK("kw", k=5))])

``ProductFeatures`` (Phase 5.3) adds squares and pairwise products of a few
columns, so linear methods such as LDA can use curved relations.

GenAI disclosure: this module was written with the help of Claude (Anthropic).
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectorMixin
from sklearn.metrics import roc_auc_score

from .config import CLASS_ORDER


def kruskal_scores(X: pd.DataFrame, y) -> pd.DataFrame:
    """Kruskal-Wallis H test of each column across the classes.

    Parameters
    ----------
    X : pd.DataFrame
        Model columns (numeric), for example the output of ``build_preprocessor``.
    y : array-like
        Class labels, aligned with ``X``.

    Returns
    -------
    pd.DataFrame
        One row per column, sorted by H (largest first), with ``H``,
        ``p_value`` and ``epsilon2`` = H / (n - 1), the effect size used in
        the EDA (0 = no difference between classes, 1 = complete separation).

    Notes
    -----
    - Kruskal-Wallis compares the classes by ranks, so it needs no normality
      and is unaffected by scaling or by the log transform.
    - A column with a single value everywhere gets H = 0 and p = 1 instead of
      the error scipy would raise.
    """
    y = np.asarray(y)
    groups = [y == c for c in np.unique(y)]
    rows = {}
    for col in X.columns:
        x = X[col].to_numpy()
        if np.unique(x).size < 2:
            rows[col] = (0.0, 1.0)
            continue
        h, p = stats.kruskal(*(x[g] for g in groups))
        rows[col] = (h, p)
    out = pd.DataFrame(rows, index=["H", "p_value"]).T
    out["epsilon2"] = out["H"] / (len(y) - 1)
    return out.sort_values("H", ascending=False)


def auc_scores(X: pd.DataFrame, y, labels: list = CLASS_ORDER) -> pd.DataFrame:
    """ROC-AUC of each column used alone as a score, one-vs-rest per class.

    Parameters
    ----------
    X : pd.DataFrame
        Model columns (numeric).
    y : array-like
        Class labels, aligned with ``X``.
    labels : list, default CLASS_ORDER
        The classes, in the order of the per-class columns.

    Returns
    -------
    pd.DataFrame
        One row per column, sorted by ``auc`` (largest first): the per-class
        AUC (``auc_Low``, ...) folded to max(AUC, 1 - AUC), and ``auc``, their
        mean (0.5 = no information, 1 = perfect separation).

    Notes
    -----
    The folding matters: a feature with high values for Low risk has an AUC
    below 0.5 for "Low vs rest", yet it separates that class just as well. Without
    folding, a protective feature would look useless.
    """
    y = np.asarray(y)
    out = {}
    for col in X.columns:
        x = X[col].to_numpy()
        per_class = []
        for c in labels:
            a = roc_auc_score(y == c, x) if np.unique(x).size > 1 else 0.5
            per_class.append(max(a, 1 - a))
        out[col] = per_class
    out = pd.DataFrame(out, index=[f"auc_{c}" for c in labels]).T
    out["auc"] = out.mean(axis=1)
    return out.sort_values("auc", ascending=False)


class SelectTopK(SelectorMixin, BaseEstimator):
    """Keep the k columns with the best Kruskal-Wallis H or ROC-AUC score.

    Parameters
    ----------
    method : {"kw", "auc"}, default "kw"
        The ranking score: Kruskal-Wallis H, or the folded one-vs-rest AUC.
    k : int, default 5
        Number of columns to keep. If larger than the number of columns, all
        are kept.

    Attributes
    ----------
    scores_ : pd.Series
        Score of each input column, in input order (learned in ``fit``).
    selected_ : list of str
        Names of the kept columns, best first.

    Notes
    -----
    Used inside a pipeline, ``fit`` sees only the training fold, so the
    ranking is learned without the validation rows. Ties are broken by
    column order (stable sort), which keeps results reproducible.
    """

    def __init__(self, method: str = "kw", k: int = 5):
        """Store the settings (sklearn convention: no work in ``__init__``).

        Parameters
        ----------
        method : {"kw", "auc"}, default "kw"
            Ranking score.
        k : int, default 5
            Number of columns to keep.

        Returns
        -------
        None

        Notes
        -----
        ``method`` is validated in ``fit``.
        """
        self.method = method
        self.k = k

    def fit(self, X, y):
        """Rank the columns of X by the chosen score.

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Training columns. Names are kept if X is a DataFrame.
        y : array-like
            Training labels.

        Returns
        -------
        SelectTopK
            The fitted selector (self).

        Raises
        ------
        ValueError
            If ``method`` is not "kw" or "auc".

        Notes
        -----
        Fitted inside a pipeline it sees only the training fold, so the ranking
        never uses validation rows.
        """
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X).add_prefix("x")
        if self.method == "kw":
            scores = kruskal_scores(X, y)["H"]
        elif self.method == "auc":
            scores = auc_scores(X, y)["auc"]
        else:
            raise ValueError(f"method must be 'kw' or 'auc', not {self.method!r}")
        self.scores_ = scores.reindex(X.columns)
        order = np.argsort(-self.scores_.to_numpy(), kind="stable")
        self._keep = np.sort(order[: min(self.k, X.shape[1])])
        self.selected_ = [X.columns[i] for i in order[: min(self.k, X.shape[1])]]
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def _get_support_mask(self) -> np.ndarray:
        """Boolean mask of the kept columns, in input order (used by SelectorMixin).

        Returns
        -------
        np.ndarray of bool, shape (n_features_in_,)
            True for the columns kept by ``fit``.

        Notes
        -----
        Called by ``SelectorMixin.transform`` and ``get_feature_names_out``.
        """
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self._keep] = True
        return mask


class CorrelationFilter(SelectorMixin, BaseEstimator):
    """Drop one column of every highly correlated pair, keeping the better-ranked one.

    Parameters
    ----------
    threshold : float, default 0.9
        Pairs with an absolute Pearson correlation above this value are
        treated as redundant.
    method : {"kw", "auc"}, default "kw"
        The ranking score that decides which column of a pair is kept.

    Attributes
    ----------
    scores_ : pd.Series
        Ranking score of each input column, in input order.
    dropped_ : dict
        For each dropped column, the kept column it was too correlated with
        and their correlation, for example ``{"waist_circumference_cm":
        ("bmi", 0.94)}``.
    selected_ : list of str
        Names of the kept columns, in input order.

    Notes
    -----
    Greedy rule: columns are visited from best to worst score, and a column
    is kept only if its |r| with every column already kept is at most
    ``threshold``. For isolated pairs this is exactly "keep the better one of
    each pair". Fitted inside a pipeline, both the correlations and the
    scores come from the training fold only.
    """

    def __init__(self, threshold: float = 0.9, method: str = "kw"):
        """Store the settings (sklearn convention: no work in ``__init__``).

        Parameters
        ----------
        threshold : float, default 0.9
            Absolute correlation above which a pair is redundant.
        method : {"kw", "auc"}, default "kw"
            Ranking score that decides which column of a pair is kept.

        Returns
        -------
        None

        Notes
        -----
        ``method`` is validated in ``fit``.
        """
        self.threshold = threshold
        self.method = method

    def fit(self, X, y):
        """Find the redundant columns of X.

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Training columns.
        y : array-like
            Training labels (used for the ranking score).

        Returns
        -------
        CorrelationFilter
            The fitted filter (self).

        Raises
        ------
        ValueError
            If ``method`` is not "kw" or "auc".

        Notes
        -----
        Correlations and scores both come from the training data passed here.
        """
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X).add_prefix("x")
        if self.method == "kw":
            scores = kruskal_scores(X, y)["H"]
        elif self.method == "auc":
            scores = auc_scores(X, y)["auc"]
        else:
            raise ValueError(f"method must be 'kw' or 'auc', not {self.method!r}")
        self.scores_ = scores.reindex(X.columns)
        corr = X.corr().abs()
        kept, self.dropped_ = [], {}
        for col in self.scores_.sort_values(ascending=False, kind="stable").index:
            partner = next((k for k in kept if corr.loc[col, k] > self.threshold), None)
            if partner is None:
                kept.append(col)
            else:
                self.dropped_[col] = (partner, float(corr.loc[col, partner]))
        self._mask = np.asarray([c in kept for c in X.columns])
        self.selected_ = [c for c in X.columns if c in kept]
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def _get_support_mask(self) -> np.ndarray:
        """Boolean mask of the kept columns, in input order (used by SelectorMixin).

        Returns
        -------
        np.ndarray of bool, shape (n_features_in_,)
            True for the columns kept by ``fit``.

        Notes
        -----
        Called by ``SelectorMixin.transform`` and ``get_feature_names_out``.
        """
        return self._mask


class ProductFeatures(TransformerMixin, BaseEstimator):
    """Append the squares and pairwise products of some columns to the data.

    Parameters
    ----------
    columns : list of str
        Names of the columns to combine (they must be in the input
        DataFrame), for example the four key numeric features.

    Attributes
    ----------
    feature_names_in_ : np.ndarray
        Input column names, set by ``fit``.

    Notes
    -----
    - With c columns it adds c squares and c(c-1)/2 products (10 new columns
      for c = 4), named ``a*b`` and ``a^2``.
    - It learns nothing in ``fit`` (no leakage). The inputs are the scaled
      columns, so the products are of z-scores; the LDA step after it
      rescales them anyway.
    """

    def __init__(self, columns: list):
        """Store the settings (sklearn convention: no work in ``__init__``).

        Parameters
        ----------
        columns : list of str
            Names of the columns to combine.

        Returns
        -------
        None

        Notes
        -----
        The names are checked against the data in ``fit``.
        """
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None):
        """Record the input column names.

        Parameters
        ----------
        X : pd.DataFrame
            Training data; must contain ``columns``.
        y : ignored

        Returns
        -------
        ProductFeatures
            self.

        Raises
        ------
        KeyError
            If a name in ``columns`` is not a column of ``X``.

        Notes
        -----
        Nothing is learned from the values, so this step cannot leak.
        """
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise KeyError(f"columns not in the data: {missing}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def _new_names(self) -> list:
        """Names of the added columns, in the order they are appended.

        Returns
        -------
        list of str
            ``a^2`` for every column, then ``a*b`` for every pair.

        Notes
        -----
        The order matches the columns appended by ``transform``.
        """
        cols = list(self.columns)
        return ([f"{a}^2" for a in cols]
                + [f"{a}*{b}" for i, a in enumerate(cols) for b in cols[i + 1:]])

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return ``X`` with the squares and products appended.

        Parameters
        ----------
        X : pd.DataFrame
            Data with the same columns as in ``fit``.

        Returns
        -------
        pd.DataFrame
            The input columns followed by the new ones.

        Notes
        -----
        The index of ``X`` is kept, so the output aligns with the labels.
        """
        cols = list(self.columns)
        new = [X[a] * X[a] for a in cols] + [X[a] * X[b] for i, a in enumerate(cols) for b in cols[i + 1:]]
        added = pd.concat(new, axis=1)
        added.columns = self._new_names()
        return pd.concat([X, added.set_axis(X.index)], axis=1)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Output column names (needed by pandas output in pipelines).

        Parameters
        ----------
        input_features : ignored
            The names seen in ``fit`` are used.

        Returns
        -------
        np.ndarray of str
            Input names followed by the new names.

        Notes
        -----
        Lets ``set_output(transform="pandas")`` name the new columns.
        """
        return np.asarray(list(self.feature_names_in_) + self._new_names(), dtype=object)
