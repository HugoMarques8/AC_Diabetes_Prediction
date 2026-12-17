"""Classifiers written by hand for the project (Phase 4).

sklearn has a Euclidean nearest-centroid classifier but no Mahalanobis one, so
the Minimum Distance classifier of the course is implemented here, with both
metrics, as a normal sklearn estimator (it works in pipelines, GridSearchCV
and ``repeated_cv``).

Usage:
    from src.classifiers import MinimumDistanceClassifier
    clf = MinimumDistanceClassifier(metric="mahalanobis").fit(X_train, y_train)
    clf.predict(X_test); clf.decision_function(X_test)

GenAI disclosure: this module was written with the help of Claude (Anthropic).
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class MinimumDistanceClassifier(ClassifierMixin, BaseEstimator):
    """Assign each sample to the class with the nearest mean (centroid).

    Parameters
    ----------
    metric : {"euclidean", "mahalanobis"}, default "euclidean"
        Distance to the class means. "mahalanobis" uses the pooled
        within-class covariance matrix S: d²(x, m) = (x - m)ᵀ S⁻¹ (x - m).

    Attributes
    ----------
    classes_ : np.ndarray
        The class labels, sorted (sklearn convention).
    means_ : np.ndarray of shape (n_classes, n_features)
        The mean of each class, in ``classes_`` order.
    covariance_ : np.ndarray of shape (n_features, n_features)
        Pooled within-class covariance (only for "mahalanobis").

    Notes
    -----
    - The pooled covariance is the sum of the within-class scatter matrices
      divided by (n - n_classes), the unbiased estimate shared by all classes.
      Its pseudo-inverse is used, so a singular matrix does not crash.
    - With a shared covariance and equal class priors, the Mahalanobis rule is
      exactly LDA's decision rule; with S = identity it is the Euclidean rule.
    - ``decision_function`` returns minus the squared distance to each class
      mean (larger = closer). It is NOT a good score for ROC-AUC: it contains
      the term xᵀS⁻¹x, the same for every class but different for every
      sample, which scrambles the ranking across samples.
    - ``predict_proba`` therefore normalises per sample: softmax(-d²/2). For
      Mahalanobis this is exactly the posterior of Gaussian classes with a
      shared covariance and equal priors; for Euclidean, with identity
      covariance. ``class_scores`` uses it for ROC-AUC. Predictions are the
      same either way.
    - The classifier ignores class sizes (no priors), so it does not favour
      the majority class.
    """

    def __init__(self, metric: str = "euclidean"):
        self.metric = metric

    def fit(self, X, y):
        """Compute the class means (and the pooled covariance for Mahalanobis).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data (scaled, for the Euclidean metric).
        y : array-like of shape (n_samples,)
            Class labels.

        Returns
        -------
        MinimumDistanceClassifier
            The fitted classifier (self).

        Raises
        ------
        ValueError
            If ``metric`` is not "euclidean" or "mahalanobis".
        """
        if self.metric not in ("euclidean", "mahalanobis"):
            raise ValueError(f"metric must be 'euclidean' or 'mahalanobis', not {self.metric!r}")
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.means_ = np.vstack([X[y == c].mean(axis=0) for c in self.classes_])
        self.n_features_in_ = X.shape[1]
        if self.metric == "mahalanobis":
            centred = X - self.means_[np.searchsorted(self.classes_, y)]   # subtract each row's class mean
            self.covariance_ = centred.T @ centred / (len(X) - len(self.classes_))
            self._precision = np.linalg.pinv(self.covariance_)
        return self

    def decision_function(self, X) -> np.ndarray:
        """Minus the squared distance from each sample to each class mean.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to score.

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
            Columns in ``classes_`` order; the largest value is the nearest class.
        """
        check_is_fitted(self, "means_")
        X = np.asarray(X, dtype=float)
        diff = X[:, None, :] - self.means_[None, :, :]                 # (n, classes, features)
        if self.metric == "mahalanobis":
            d2 = np.einsum("ncf,fg,ncg->nc", diff, self._precision, diff)
        else:
            d2 = (diff ** 2).sum(axis=2)
        return -d2

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities softmax(-d²/2), normalised per sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to score.

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
            Columns in ``classes_`` order; each row sums to 1.

        Notes
        -----
        The maximum of each row is subtracted before the exponential, which
        changes nothing mathematically but avoids overflow for distant samples.
        """
        logits = self.decision_function(X) / 2
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        """Predict the class with the nearest mean.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        np.ndarray of shape (n_samples,)
            Predicted class labels.
        """
        return self.classes_[self.decision_function(X).argmax(axis=1)]
