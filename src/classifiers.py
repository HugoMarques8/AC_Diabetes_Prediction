"""Classifiers written by hand for the project (Phase 4).

sklearn has a Euclidean nearest-centroid classifier but no Mahalanobis one, so
the Minimum Distance classifier of the course is implemented here, with both
metrics, as a normal sklearn estimator (it works in pipelines, GridSearchCV
and ``repeated_cv``).

``WeightedDecision`` (Phase 5.3) wraps any probabilistic classifier and moves
its class boundaries: it predicts argmax_k w_k P(k | x), with the weights w
chosen for macro-F1 by an inner cross-validation on the training data.

Usage:
    from src.classifiers import MinimumDistanceClassifier
    clf = MinimumDistanceClassifier(metric="mahalanobis").fit(X_train, y_train)
    clf.predict(X_test); clf.decision_function(X_test)

GenAI disclosure: this module was written with the help of Claude (Anthropic).
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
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
        """Store the settings (sklearn convention: no work in ``__init__``).

        Parameters
        ----------
        metric : {"euclidean", "mahalanobis"}, default "euclidean"
            Distance used to find the nearest class mean.

        Returns
        -------
        None

        Notes
        -----
        Validation happens in ``fit``, so ``set_params`` and ``clone`` work as
        sklearn expects.
        """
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

        Notes
        -----
        The Mahalanobis covariance is pooled within classes (divided by n - C), and
        its pseudo-inverse is used so a singular matrix does not fail.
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

        Notes
        -----
        These raw scores rank classes within one sample but not samples against
        each other; use ``predict_proba`` for ROC-AUC (see the class Notes).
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

        Notes
        -----
        Equivalent to the argmax of ``decision_function``; class sizes are ignored.
        """
        return self.classes_[self.decision_function(X).argmax(axis=1)]


class WeightedDecision(ClassifierMixin, BaseEstimator):
    """Predict argmax_k w_k P(k | x): a probabilistic classifier with shifted class boundaries.

    Parameters
    ----------
    estimator : sklearn classifier with ``predict_proba``
        The base classifier (cloned, never changed).
    weighted : list of str, default ("Moderate", "High")
        Classes whose weight is tuned; every other class keeps weight 1.
    grid : sequence of float, default 0.6, 0.65, ..., 2.0
        Candidate values for each tuned weight.
    cv : int, default 5
        Folds of the inner cross-validation that chooses the weights.
    random_state : int, default 0
        Seed of the inner folds.

    Attributes
    ----------
    estimator_ : fitted classifier
        The base classifier fitted on all the training data.
    classes_ : np.ndarray
        Class labels (those of ``estimator_``).
    weights_ : dict
        Chosen weight per class.
    inner_f1_ : float
        Inner-CV macro-F1 of the chosen weights.

    Notes
    -----
    - The weights are chosen on out-of-fold probabilities of the **training
      data only** (inner CV), then the base classifier is refitted on all of
      it. Inside ``repeated_cv`` the outer validation fold is never used to
      choose the weights.
    - ``predict_proba`` returns the base classifier's probabilities
      unchanged, so ROC-AUC does not change; only the decisions move.
    - Weights of 1 reproduce the base classifier's predictions.
    """

    def __init__(self, estimator, weighted=("Moderate", "High"), grid=None, cv: int = 5,
                 random_state: int = 0):
        """Store the settings (sklearn convention: no work in ``__init__``).

        Parameters
        ----------
        estimator : sklearn classifier with ``predict_proba``
            Base classifier (cloned in ``fit``).
        weighted : sequence of str, default ("Moderate", "High")
            Classes whose weight is tuned.
        grid : sequence of float or None, default None
            Candidate weights; None means 0.6, 0.65, ..., 2.0.
        cv : int, default 5
            Folds of the inner cross-validation.
        random_state : int, default 0
            Seed of the inner folds.

        Returns
        -------
        None

        Notes
        -----
        The default grid is built in ``fit``, so the stored ``grid`` stays None
        and cloning keeps the parameters unchanged.
        """
        self.estimator = estimator
        self.weighted = weighted
        self.grid = grid
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        """Choose the class weights by inner CV, then fit the base classifier on all the data.

        Parameters
        ----------
        X : array-like or pd.DataFrame
            Training features.
        y : array-like
            Training labels.

        Returns
        -------
        WeightedDecision
            self.

        Notes
        -----
        The weights are searched on a grid over out-of-fold probabilities of the
        training data (inner CV), maximising macro-F1; the base classifier is then
        refitted on all of the training data.
        """
        y = np.asarray(y)
        grid = np.round(np.arange(0.6, 2.0001, 0.05), 2) if self.grid is None else np.asarray(self.grid)
        folds = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
        proba = cross_val_predict(clone(self.estimator), X, y, cv=folds, method="predict_proba")
        self.classes_ = np.unique(y)                               # cross_val_predict orders columns like this
        idx = [list(self.classes_).index(c) for c in self.weighted]
        best_f1, best_w = -1.0, np.ones(len(self.classes_))
        for values in np.array(np.meshgrid(*[grid] * len(idx))).T.reshape(-1, len(idx)):
            w = np.ones(len(self.classes_))
            w[idx] = values
            score = f1_score(y, self.classes_[(proba * w).argmax(axis=1)], average="macro")
            if score > best_f1 + 1e-12:                             # strict: ties keep the earlier (smaller) weights
                best_f1, best_w = score, w
        self.weights_ = dict(zip(self.classes_, best_w))
        self.inner_f1_ = best_f1
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities of the base classifier (unchanged by the weights).

        Parameters
        ----------
        X : array-like or pd.DataFrame
            Samples.

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
            Columns in ``classes_`` order.

        Notes
        -----
        Unchanged probabilities keep the ROC-AUC of the base classifier.
        """
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        """Class with the largest weighted probability.

        Parameters
        ----------
        X : array-like or pd.DataFrame
            Samples.

        Returns
        -------
        np.ndarray
            Predicted labels.

        Notes
        -----
        With all weights equal to 1 this is the base classifier's prediction.
        """
        w = np.array([self.weights_[c] for c in self.classes_])
        return self.classes_[(self.predict_proba(X) * w).argmax(axis=1)]
