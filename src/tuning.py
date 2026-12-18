"""Hyperparameter tuning over the three Phase 3 feature sets (Phase 4).

Every classifier is tuned together with its feature set: all 20 columns,
Kruskal-Wallis top-k (k tuned) or LDA-2. The protocol (option A, see README):

1. ``tune`` runs one ``GridSearchCV`` (stratified 5-fold, macro-F1) on the
   development set, with its own fold seed (SEED + 1), and picks the best
   configuration;
2. the chosen configuration is scored with ``repeated_cv`` on the 50 standard
   splits (SEED), the numbers used to compare classifiers;
3. ``nested_cv`` measures how optimistic step 2 is, by repeating the search
   inside each of the 50 training folds (used on a few fast classifiers).

Results are cached in ``results/p4_<name>_*.csv``; delete them to recompute.
``load_tuned`` rebuilds a tuned pipeline from that cache (used in Phase 5).

Usage:
    from src.tuning import tune
    out = tune("knn", KNeighborsClassifier(), {"n_neighbors": [5, 15, 25]}, X_dev, y_dev)
    out["best"], out["cv"], out["grid"]

GenAI disclosure: this module was written with the help of Claude (Anthropic).
"""

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold

from .config import CLASS_ORDER, CV_FOLDS, CV_REPEATS, RESULTS_DIR, SEED
from .evaluate import class_scores, compute_metrics, repeated_cv, save_results
from .features import SelectTopK
from .preprocess import make_model_pipeline

FEATURE_SETS = ["all", "kw", "lda2"]   # the three sets chosen in Phase 3
KW_K = list(range(2, 9))               # sizes tried for the Kruskal-Wallis top-k set
TUNE_SEED = SEED + 1                   # fold seed of the search, different from the 50 evaluation splits


def feature_step(feature_set: str):
    """The pipeline step for one feature set.

    Parameters
    ----------
    feature_set : {"all", "kw", "lda2"}
        All 20 columns, Kruskal-Wallis top-k, or LDA reduction to 2 components.

    Returns
    -------
    sklearn transformer or "passthrough"
        The unfitted step placed under the name ``features``.

    Raises
    ------
    ValueError
        If ``feature_set`` is unknown.

    Notes
    -----
    "kw" returns ``SelectTopK`` with its default k; ``build_pipeline`` and the
    grid set k afterwards.
    """
    if feature_set == "all":
        return "passthrough"
    if feature_set == "kw":
        return SelectTopK("kw", k=5)
    if feature_set == "lda2":
        return LinearDiscriminantAnalysis(n_components=2)
    raise ValueError(f"unknown feature set {feature_set!r}")


def search_space(param_grid: dict, feature_sets: list = FEATURE_SETS) -> list:
    """Combine a classifier's grid with the feature sets into a GridSearchCV grid.

    Parameters
    ----------
    param_grid : dict
        Classifier hyperparameters without prefix, e.g. ``{"n_neighbors": [5, 15]}``.
    feature_sets : list of str, default FEATURE_SETS
        The feature sets to search.

    Returns
    -------
    list of dict
        One sub-grid per feature set, with keys prefixed ``clf__`` and the
        ``features`` step (plus ``features__k`` for the top-k set).

    Notes
    -----
    A list of sub-grids lets ``k`` be tuned only where it exists, so the
    search has no duplicate configurations.
    """
    clf_grid = {f"clf__{p}": list(v) for p, v in param_grid.items()}
    grids = []
    for fs in feature_sets:
        g = {"features": [feature_step(fs)], **clf_grid}
        if fs == "kw":
            g["features__k"] = KW_K
        grids.append(g)
    return grids


def build_pipeline(classifier, feature_set: str, k: int | None, clf_params: dict):
    """Build the full pipeline for one configuration.

    Parameters
    ----------
    classifier : sklearn classifier
        Unfitted classifier (cloned, not changed).
    feature_set : str
        One of FEATURE_SETS.
    k : int or None
        Size of the top-k set (only for "kw").
    clf_params : dict
        Classifier hyperparameters, without prefix.

    Returns
    -------
    sklearn.pipeline.Pipeline
        prep -> features -> clf, unfitted.

    Notes
    -----
    Rebuilds exactly the pipeline that ``tune`` scored, so cached grid results
    can be turned back into a model (see ``load_tuned``).
    """
    step = feature_step(feature_set)
    if feature_set == "kw":
        step.set_params(k=int(k))
    clf = clone(classifier).set_params(**clf_params)
    return make_model_pipeline(clf, extra_steps=[("features", step)])


def _label(features) -> str:
    """Feature-set name of a ``features`` step value.

    Parameters
    ----------
    features : transformer or "passthrough"
        The value GridSearchCV put in the ``features`` step.

    Returns
    -------
    str
        "all", "kw" or "lda2".

    Notes
    -----
    Used to name the feature set of each grid row in the saved results.
    """
    if isinstance(features, str):
        return "all"
    return "kw" if isinstance(features, SelectTopK) else "lda2"


def _grid_table(search: GridSearchCV) -> pd.DataFrame:
    """Turn ``cv_results_`` into a tidy, saveable table.

    Parameters
    ----------
    search : fitted GridSearchCV

    Returns
    -------
    pd.DataFrame
        One row per configuration: ``feature_set``, ``k``, ``clf_params``
        (JSON text), one column per classifier hyperparameter,
        ``mean_f1``, ``std_f1`` and ``rank``.

    Notes
    -----
    JSON keeps the hyperparameters readable and lets the best configuration
    be rebuilt from the saved file without re-running the search.
    """
    res = search.cv_results_
    rows = []
    for i, params in enumerate(res["params"]):
        clf_params = {p.removeprefix("clf__"): v for p, v in params.items() if p.startswith("clf__")}
        rows.append({"feature_set": _label(params["features"]), "k": params.get("features__k", np.nan),
                     "clf_params": json.dumps(clf_params), **clf_params,
                     "mean_f1": res["mean_test_score"][i], "std_f1": res["std_test_score"][i],
                     "rank": int(res["rank_test_score"][i])})
    return pd.DataFrame(rows)


def tune(name: str, classifier, param_grid: dict, X, y, feature_sets: list = FEATURE_SETS,
         n_jobs: int = -1) -> dict:
    """Tune a classifier with its feature set, then evaluate the best configuration on the 50 splits.

    Parameters
    ----------
    name : str
        Short identifier, used for the cache files ``results/p4_<name>_grid.csv``
        and ``results/p4_<name>_cv.csv``.
    classifier : sklearn classifier
        Unfitted classifier with default values for the parameters not tuned.
    param_grid : dict
        Classifier hyperparameters to search, without prefix.
    X : pd.DataFrame
        Development features.
    y : array-like
        Development labels.
    feature_sets : list of str, default FEATURE_SETS
        Feature sets to search.
    n_jobs : int, default -1
        CPU cores for the search.

    Returns
    -------
    dict
        ``grid``: DataFrame of every configuration (see ``_grid_table``);
        ``best``: the best row of ``grid`` (a Series);
        ``pipeline``: the unfitted best pipeline;
        ``cv``: its per-split results from ``repeated_cv`` (50 rows).

    Notes
    -----
    - The search uses 5 folds shuffled with TUNE_SEED; the evaluation uses
      the 50 standard splits (SEED). Different folds reduce, but do not
      remove, the optimism of choosing and scoring on the same data;
      ``nested_cv`` measures it.
    - Ties in the search are broken by GridSearchCV's order (first best).
    """
    y = np.asarray(y).astype(str)
    grid_path = RESULTS_DIR / f"p4_{name}_grid.csv"
    if grid_path.exists():
        grid = pd.read_csv(grid_path)
    else:
        search = GridSearchCV(
            make_model_pipeline(clone(classifier), extra_steps=[("features", "passthrough")]),
            search_space(param_grid, feature_sets), scoring="f1_macro",
            cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=TUNE_SEED),
            n_jobs=n_jobs, refit=False)
        search.fit(X, y)
        grid = _grid_table(search)
        save_results(grid, f"p4_{name}_grid")
    best = grid.sort_values(["rank", "mean_f1"], ascending=[True, False]).iloc[0]
    k = None if pd.isna(best["k"]) else int(best["k"])
    pipeline = build_pipeline(classifier, best["feature_set"], k, json.loads(best["clf_params"]))

    cv_path = RESULTS_DIR / f"p4_{name}_cv.csv"
    if cv_path.exists():
        cv = pd.read_csv(cv_path)
    else:
        cv = repeated_cv(pipeline, X, y)
        save_results(cv, f"p4_{name}_cv")
    return {"grid": grid, "best": best, "pipeline": pipeline, "cv": cv}


def load_tuned(name: str, classifier) -> dict:
    """Rebuild a classifier tuned in Phase 4 from its cached results, without refitting anything.

    Parameters
    ----------
    name : str
        The name used with ``tune`` (e.g. "qda"); reads
        ``results/p4_<name>_grid.csv`` and ``results/p4_<name>_cv.csv``.
    classifier : sklearn classifier
        The same unfitted base classifier that was passed to ``tune``
        (fixed settings such as ``random_state`` or ``kernel`` must match).

    Returns
    -------
    dict
        Same keys as ``tune``: ``grid``, ``best``, ``pipeline`` (unfitted)
        and ``cv``.

    Raises
    ------
    FileNotFoundError
        If the Phase 4 cache files of ``name`` do not exist (run
        ``notebooks/04_classification.ipynb`` first).

    Notes
    -----
    The best configuration is chosen exactly as in ``tune`` (rank, then
    mean macro-F1), so the pipeline is the one evaluated in Phase 4.
    """
    grid_path = RESULTS_DIR / f"p4_{name}_grid.csv"
    cv_path = RESULTS_DIR / f"p4_{name}_cv.csv"
    for path in (grid_path, cv_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run notebooks/04_classification.ipynb first")
    grid = pd.read_csv(grid_path)
    best = grid.sort_values(["rank", "mean_f1"], ascending=[True, False]).iloc[0]
    k = None if pd.isna(best["k"]) else int(best["k"])
    pipeline = build_pipeline(classifier, best["feature_set"], k, json.loads(best["clf_params"]))
    return {"grid": grid, "best": best, "pipeline": pipeline, "cv": pd.read_csv(cv_path)}


def _nested_split(classifier, param_grid, X, y, train_idx, val_idx, feature_sets) -> dict:
    """Tune on one outer training fold and score its validation fold (one nested-CV split).

    Parameters
    ----------
    classifier : sklearn classifier
    param_grid : dict
    X : pd.DataFrame
    y : np.ndarray of str
    train_idx, val_idx : array of int
        Positions of the outer training and validation folds.
    feature_sets : list of str

    Returns
    -------
    dict
        Metrics on the validation fold, plus the chosen ``feature_set``, ``k``
        and ``clf_params``.

    Notes
    -----
    The inner search sees only the outer training fold, so the validation
    fold plays no part in choosing the configuration.
    """
    search = GridSearchCV(
        make_model_pipeline(clone(classifier), extra_steps=[("features", "passthrough")]),
        search_space(param_grid, feature_sets), scoring="f1_macro",
        cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=TUNE_SEED), n_jobs=1, refit=True)
    search.fit(X.iloc[train_idx], y[train_idx])
    X_val, y_val = X.iloc[val_idx], y[val_idx]
    model = search.best_estimator_
    m = compute_metrics(y_val, model.predict(X_val), class_scores(model, X_val, CLASS_ORDER), CLASS_ORDER)
    p = search.best_params_
    return {**m, "feature_set": _label(p["features"]), "k": p.get("features__k", np.nan),
            "clf_params": json.dumps({q.removeprefix("clf__"): v for q, v in p.items() if q.startswith("clf__")})}


def nested_cv(name: str, classifier, param_grid: dict, X, y, feature_sets: list = FEATURE_SETS,
              n_jobs: int = -1) -> pd.DataFrame:
    """Fully nested CV: repeat the whole search inside each of the 50 outer training folds.

    Parameters
    ----------
    name : str
        Identifier for the cache file ``results/p4_<name>_nested.csv``.
    classifier, param_grid, X, y, feature_sets
        As in ``tune``.
    n_jobs : int, default -1
        Outer splits run in parallel on this many cores.

    Returns
    -------
    pd.DataFrame
        One row per outer split (same 50 splits as ``repeated_cv``): the
        metrics and the configuration chosen in that split.

    Notes
    -----
    Its mean is an unbiased estimate of "tune, then predict"; comparing it
    with ``tune(...)["cv"]`` on the same splits measures the optimism of
    option A. It costs about 50 times one search, so it is used only on fast
    classifiers.
    """
    path = RESULTS_DIR / f"p4_{name}_nested.csv"
    if path.exists():
        return pd.read_csv(path)
    y = np.asarray(y).astype(str)
    splits = RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=SEED).split(X, y)
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_nested_split)(classifier, param_grid, X, y, tr, va, feature_sets) for tr, va in splits)
    out = pd.DataFrame(rows)
    out.insert(0, "repeat", np.arange(len(out)) // CV_FOLDS)
    out.insert(1, "fold", np.arange(len(out)) % CV_FOLDS)
    save_results(out, f"p4_{name}_nested")
    return out
