"""Evaluation metrics and the evaluation protocol for the 3-class diabetes-risk problem.

sklearn has no specificity function, so this module computes it from the
confusion matrix. It also gathers in one place all the metrics the assignment
asks for, and the protocol of Phase 2, so every classifier is evaluated the
same way:

- ``repeated_cv``: stratified 5-fold CV repeated 10 times on the development
  set (50 splits), returning the metrics of every split;
- ``summarise``: mean ± std and median [IQR] over those splits;
- ``evaluate_holdout``: fit on the whole development set and score the
  hold-out test set, **once, in Phase 5 only**.

Usage:
    from src.evaluate import compute_metrics, repeated_cv, summarise
    m = compute_metrics(y_true, y_pred, y_score, labels=CLASS_ORDER)
    folds = repeated_cv(make_model_pipeline(KNeighborsClassifier()), X_dev, y_dev)
    summarise(folds)

GenAI disclosure: this module was written with the help of Claude (Anthropic).
"""

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

from .config import CLASS_ORDER, CV_FOLDS, CV_REPEATS, RESULTS_DIR, SEED

# The metrics compute_metrics returns, in report order.
METRICS = ["accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc"]


def specificity_scores(y_true, y_pred, labels: list) -> np.ndarray:
    """Compute the specificity of each class, one-vs-rest.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        The true class labels.
    y_pred : array-like of shape (n_samples,)
        The predicted class labels.
    labels : list
        The classes, in the order the results should follow, for example
        ``["Low", "Moderate", "High"]``.

    Returns
    -------
    np.ndarray of shape (n_classes,)
        The specificity of each class, in the order of ``labels``:
        ``TN / (TN + FP)``, where class k is "positive" and every other class
        is "negative".

    Notes
    -----
    - From the confusion matrix ``C`` (rows are the true class, columns the
      predicted class):

      - ``TP = C[k, k]``
      - ``FP`` = the column sum minus TP (predicted k, but not k)
      - ``FN`` = the row sum minus TP (truly k, but predicted as something else)
      - ``TN`` = everything else

    - Specificity is the sensitivity (recall) of the "not k" group. A classifier
      that never predicts k has a specificity of 1 for k.
    - If a class has no negatives (TN + FP = 0), its specificity is NaN instead
      of a division error. That cannot happen with 3 classes present.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tn + fp > 0, tn / (tn + fp), np.nan)


def compute_metrics(y_true, y_pred, y_score, labels: list) -> dict:
    """Compute every metric the assignment asks for, macro-averaged over the classes.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        The true class labels.
    y_pred : array-like of shape (n_samples,)
        The predicted class labels.
    y_score : array-like of shape (n_samples, n_classes) or None
        A score per class, such as ``predict_proba`` output. **Its columns must
        follow the order of ``labels``.** Pass None when the classifier has no
        scores; ``roc_auc`` is then NaN.
    labels : list
        The classes, in order, for example ``CLASS_ORDER``.

    Returns
    -------
    dict
        ``accuracy``, ``sensitivity``, ``specificity``, ``precision``, ``f1``
        and ``roc_auc``, all floats in [0, 1]. Every metric except accuracy is
        the macro average: the unweighted mean over the classes.

    Notes
    -----
    - Macro averaging gives each class the same weight. The minority class
      (High, 15 %) therefore counts as much as Low (60 %), which is what we want
      with imbalanced classes. Accuracy alone would reward predicting "Low".
    - ``precision`` uses ``zero_division=0``: a class that is never predicted
      gets a precision of 0 instead of a warning.
    - ``roc_auc`` is one-vs-rest and macro-averaged. For each class k, the
      binary AUC of "k against all the others" uses column k of ``y_score``,
      and the mean is taken over the classes. The same value comes from
      ``roc_auc_score(..., multi_class="ovr")``. We compute it ourselves because
      sklearn requires ``labels`` in alphabetical order, while ours follow the
      risk order. Constant scores give 0.5, which is chance level.
    - sklearn's ``predict_proba`` orders its columns by ``clf.classes_``, which
      is sorted **alphabetically** (High, Low, Moderate). Reorder the columns to
      ``labels`` before calling this function.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "specificity": float(np.nanmean(specificity_scores(y_true, y_pred, labels))),
        "precision": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "roc_auc": np.nan,
    }
    if y_score is not None:
        y_true_arr = np.asarray(y_true)
        y_score_arr = np.asarray(y_score)
        # One-vs-rest AUC for each class (class k against all others), then the mean.
        per_class = [roc_auc_score(y_true_arr == k, y_score_arr[:, i]) for i, k in enumerate(labels)]
        metrics["roc_auc"] = float(np.mean(per_class))
    return metrics


def class_scores(model, X, labels: list = CLASS_ORDER) -> np.ndarray | None:
    """Get one score per class from a fitted model, with columns in ``labels`` order.

    Parameters
    ----------
    model : fitted sklearn estimator or Pipeline
        The trained classifier.
    X : pd.DataFrame
        The rows to score.
    labels : list, default CLASS_ORDER
        The class order wanted for the columns.

    Returns
    -------
    np.ndarray of shape (n_samples, n_classes), or None
        ``predict_proba`` if the model has it, otherwise ``decision_function``,
        with columns reordered from ``model.classes_`` to ``labels``. None if
        the model has neither (its ROC-AUC is then NaN).

    Notes
    -----
    ``model.classes_`` is alphabetical (High, Low, Moderate), hence the
    reordering. A decision function is fine for ROC-AUC, which only uses the
    ranking of the scores, not their scale.
    """
    order = [list(model.classes_).index(c) for c in labels]
    for method in ("predict_proba", "decision_function"):
        if hasattr(model, method):
            scores = np.asarray(getattr(model, method)(X))
            if scores.ndim == 2 and scores.shape[1] == len(labels):
                return scores[:, order]
    return None


def _fit_and_score(pipeline, X: pd.DataFrame, y: pd.Series, train_idx, val_idx,
                   labels: list) -> dict:
    """Fit a fresh copy of the pipeline on one training fold and score its validation fold.

    Parameters
    ----------
    pipeline : sklearn estimator or Pipeline
        Unfitted model; it is cloned, so the caller's object is never changed.
    X : pd.DataFrame
        All development features.
    y : pd.Series
        All development labels (plain strings).
    train_idx, val_idx : array of int
        Row positions of the training and validation folds.
    labels : list
        Class order for the metrics.

    Returns
    -------
    dict
        The metrics of ``compute_metrics`` on the validation fold, plus
        ``fit_seconds`` (training time of this fold).

    Notes
    -----
    Cloning inside the function means every fold starts from an unfitted
    pipeline: preprocessing and model see only that fold's training rows.
    """
    model = clone(pipeline)
    start = time.perf_counter()
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    fit_seconds = time.perf_counter() - start
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    metrics = compute_metrics(y_val, model.predict(X_val), class_scores(model, X_val, labels), labels)
    return {**metrics, "fit_seconds": fit_seconds}


def repeated_cv(pipeline, X: pd.DataFrame, y: pd.Series, n_splits: int = CV_FOLDS,
                n_repeats: int = CV_REPEATS, seed: int = SEED, labels: list = CLASS_ORDER,
                n_jobs: int = -1) -> pd.DataFrame:
    """Evaluate a pipeline with repeated stratified k-fold cross-validation.

    Parameters
    ----------
    pipeline : sklearn estimator or Pipeline
        The unfitted model, usually from ``make_model_pipeline``.
    X : pd.DataFrame
        Development features (never the hold-out test set).
    y : array-like
        Development labels; converted to plain strings.
    n_splits : int, default CV_FOLDS (5)
        Folds per repeat.
    n_repeats : int, default CV_REPEATS (10)
        Number of repeats, each with a different shuffle.
    seed : int, default SEED
        Random state of the fold assignment.
    labels : list, default CLASS_ORDER
        Class order for the metrics.
    n_jobs : int, default -1
        Folds run in parallel on this many CPU cores (-1 = all).

    Returns
    -------
    pd.DataFrame
        One row per split (``n_splits * n_repeats`` rows), with columns
        ``repeat``, ``fold``, the metrics in ``METRICS`` and ``fit_seconds``.

    Notes
    -----
    - With the same ``seed``, every model is evaluated on **the same 50
      splits**. Two models can therefore be compared split by split (a paired
      comparison), which removes the variation caused by the splits.
    - Results do not depend on ``n_jobs``: each split is fitted independently
      from a clone of the pipeline.
    - The 50 scores are not independent (training folds overlap), so their
      std describes the spread of the estimate, not a formal standard error.
    """
    y = pd.Series(np.asarray(y).astype(str), index=X.index)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    splits = list(cv.split(X, y))
    scores = Parallel(n_jobs=n_jobs)(
        delayed(_fit_and_score)(pipeline, X, y, tr, va, labels) for tr, va in splits
    )
    out = pd.DataFrame(scores)
    out.insert(0, "repeat", np.arange(len(splits)) // n_splits)
    out.insert(1, "fold", np.arange(len(splits)) % n_splits)
    return out


def summarise(results: pd.DataFrame, metrics: list = METRICS, decimals: int = 3) -> pd.DataFrame:
    """Summarise per-split results as mean ± std and median [IQR].

    Parameters
    ----------
    results : pd.DataFrame
        Output of ``repeated_cv`` (one row per split).
    metrics : list of str, default METRICS
        The metric columns to summarise.
    decimals : int, default 3
        Rounding of the formatted text columns.

    Returns
    -------
    pd.DataFrame
        One row per metric with numeric columns ``mean``, ``std``, ``median``,
        ``q1``, ``q3``, and text columns ``mean ± std`` and ``median [IQR]``
        (IQR written as ``q1–q3``), ready for the report tables.

    Notes
    -----
    The assignment asks for both summaries. Mean ± std is the usual one; the
    median and IQR are robust to a single unlucky split.
    """
    r = results[metrics]
    out = pd.DataFrame({"mean": r.mean(), "std": r.std(), "median": r.median(),
                        "q1": r.quantile(0.25), "q3": r.quantile(0.75)})
    f = f"{{:.{decimals}f}}"
    out["mean ± std"] = [f"{f.format(m)} ± {f.format(s)}" for m, s in zip(out["mean"], out["std"])]
    out["median [IQR]"] = [f"{f.format(m)} [{f.format(a)}–{f.format(b)}]"
                           for m, a, b in zip(out["median"], out["q1"], out["q3"])]
    return out


def evaluate_holdout(pipeline, X_dev: pd.DataFrame, y_dev, X_test: pd.DataFrame, y_test,
                     labels: list = CLASS_ORDER):
    """Fit on the whole development set and score the hold-out test set. Phase 5 only.

    Parameters
    ----------
    pipeline : sklearn estimator or Pipeline
        The final, already-chosen model (unfitted).
    X_dev, y_dev : DataFrame, array-like
        The development set (80 %).
    X_test, y_test : DataFrame, array-like
        The hold-out test set (20 %).
    labels : list, default CLASS_ORDER
        Class order for the metrics.

    Returns
    -------
    (Pipeline, dict)
        The model fitted on all development rows, and its metrics from
        ``compute_metrics`` on the test set.

    Notes
    -----
    Call this **once per final model, after every choice is made**. Using the
    test score to choose between models or settings would make it optimistic,
    which is exactly what the hold-out set is there to prevent.
    """
    model = clone(pipeline).fit(X_dev, np.asarray(y_dev).astype(str))
    y_test = np.asarray(y_test).astype(str)
    return model, compute_metrics(y_test, model.predict(X_test), class_scores(model, X_test, labels), labels)


def save_results(results: pd.DataFrame, name: str) -> "Path":
    """Save a results table to ``results/<name>.csv``.

    Parameters
    ----------
    results : pd.DataFrame
        For example the per-split output of ``repeated_cv``.
    name : str
        File name without extension, for example ``"cv_knn_k15"``.

    Returns
    -------
    pathlib.Path
        The path of the written file.

    Notes
    -----
    Keeping the per-split scores (not only the summary) lets later phases
    run paired comparisons and redraw figures without refitting.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    results.to_csv(path, index=False)
    return path
