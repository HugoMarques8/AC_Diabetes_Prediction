"""The data generator's own risk formula: a Bayes-optimal "oracle" for reference.

The dataset is synthetic, and its generator (``data/raw/generate_dataset.py``,
read but **never executed**) builds the label from a noise-free log-odds score
f(x) plus Gaussian noise N(0, 1.5²), cut at its 60th and 85th percentiles.
Knowing f(x) gives the best classifier possible (the oracle) and, for each
patient, the true probability of each class. It uses knowledge from outside
the data, so it is a reference for analysis (ceiling, error analysis,
interpretation), never a competing model.

Usage:
    from src.oracle import risk_score, cut_points, oracle_proba
    f = risk_score(X)
    t1, t2 = cut_points(f, rng=np.random.default_rng(SEED))
    P = oracle_proba(f, t1, t2)        # columns Low, Moderate, High

GenAI disclosure: this module was written with the help of Claude (Anthropic).
The formula is copied from the generator script, as in notebook 01 (1.8).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

NOISE_SD = 1.5            # standard deviation of the generator's label noise
CUT_PERCENTILES = (60, 85)  # Low below the 60th percentile, High from the 85th


def risk_score(d: pd.DataFrame) -> pd.Series:
    """Noise-free risk score f(x) of the data generator, re-written from its formula.

    Parameters
    ----------
    d : pd.DataFrame
        Must contain ``age``, ``bmi``, ``family_history_diabetes``,
        ``hba1c_level`` and ``fasting_blood_sugar``.

    Returns
    -------
    pd.Series
        f(x), the log-odds before the noise is added (higher = riskier),
        with the index of ``d``.

    Notes
    -----
    Copied term by term from the label part of the generator. The CSV values
    are already rounded and clipped as they were when the label was made, so
    f(x) is exact. None of these five columns has missing values.
    """
    age, bmi = d["age"].astype(float), d["bmi"].astype(float)
    hba1c, fbs = d["hba1c_level"].astype(float), d["fasting_blood_sugar"].astype(float)
    fam = (d["family_history_diabetes"].astype(str) == "Yes").astype(float)
    return (-12 + 0.03 * age + 0.05 * bmi + 0.5 * fam + 0.8 * hba1c + 0.005 * fbs
            + 0.001 * age * bmi + 0.005 * hba1c * fbs)


def cut_points(score: pd.Series, rng: np.random.Generator, n_draws: int = 200) -> tuple:
    """Estimate the generator's two cut points on the noisy score.

    Parameters
    ----------
    score : pd.Series
        Noise-free scores f(x) of the patients that define the percentiles.
    rng : np.random.Generator
        Seeded random generator for the simulated noise.
    n_draws : int, default 200
        Noise draws per patient.

    Returns
    -------
    tuple of (float, float)
        t1 (Low/Moderate) and t2 (Moderate/High): the 60th and 85th
        percentiles of f(x) + noise.

    Notes
    -----
    The generator took the percentiles of its single noisy draw over all
    15,000 patients. Averaging over many simulated draws removes most of the
    randomness; with the development patients only, the estimate is slightly
    different from the generator's, which is negligible next to the noise
    (sd 1.5).
    """
    noisy = (score.to_numpy()[:, None] + rng.normal(0, NOISE_SD, size=(len(score), n_draws))).ravel()
    t1, t2 = np.percentile(noisy, CUT_PERCENTILES)
    return float(t1), float(t2)


def oracle_proba(score: pd.Series, t1: float, t2: float) -> np.ndarray:
    """True class probabilities P(Low/Moderate/High | x) given the noise-free score.

    Parameters
    ----------
    score : pd.Series
        Noise-free risk scores f(x).
    t1, t2 : float
        Cut points between Low/Moderate and Moderate/High.

    Returns
    -------
    np.ndarray of shape (n, 3)
        Columns in the order Low, Moderate, High; each row sums to 1.

    Notes
    -----
    The label is Low when f + noise < t1 and High when f + noise >= t2, with
    noise ~ N(0, 1.5²), so P(Low) = Φ((t1 - f) / 1.5) and
    P(High) = 1 - Φ((t2 - f) / 1.5).
    """
    f = np.asarray(score, dtype=float)
    p_low = norm.cdf((t1 - f) / NOISE_SD)
    p_high = 1 - norm.cdf((t2 - f) / NOISE_SD)
    return np.column_stack([p_low, 1 - p_low - p_high, p_high])
