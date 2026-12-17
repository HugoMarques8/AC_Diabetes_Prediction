"""Evaluation metrics for the 3-class diabetes-risk problem.

sklearn has no specificity function, so this module computes it from the
confusion matrix. It also gathers in one place all the metrics the assignment
asks for, computed the same way for every classifier.

Usage:
    from src.evaluate import specificity_scores, compute_metrics
    spec = specificity_scores(y_true, y_pred, labels=CLASS_ORDER)
    m = compute_metrics(y_true, y_pred, y_score, labels=CLASS_ORDER)

GenAI disclosure: this module was written with the help of Claude (Anthropic).
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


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
