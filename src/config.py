"""Project-wide constants: random seed, paths, target and feature groups.

Every notebook and script takes these values from here, so a change made here
applies everywhere.

GenAI disclosure: this module was written with the help of Claude (Anthropic).
"""

from pathlib import Path

# --- Reproducibility ---------------------------------------------------------
# Use this for every `random_state` and every numpy Generator.
SEED = 42

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RAW_CSV = RAW_DIR / "diabetes_risk.csv"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
SPLITS_DIR = ROOT / "data" / "splits"
HOLDOUT_CSV = SPLITS_DIR / "holdout.csv"  # rows of the hold-out test set (Phase 2)

# --- Partitioning (Phase 2) ---------------------------------------------------
TEST_SIZE = 0.2   # share of rows in the hold-out test set
CV_FOLDS = 5      # stratified folds per cross-validation repeat
CV_REPEATS = 10   # repeats of the k-fold CV, each with a different shuffle

# --- Target ------------------------------------------------------------------
TARGET = "diabetes_risk"
CLASS_ORDER = ["Low", "Moderate", "High"]  # ordered: Low < Moderate < High

# --- Features ----------------------------------------------------------------
DROP = ["patient_id"]  # an identifier with no predictive meaning

NUMERIC = [
    "age",
    "bmi",
    "hours_sleep_per_night",
    "stress_level",  # integer scale 1-10, treated as numeric
    "fasting_blood_sugar",
    "hba1c_level",
    "blood_pressure_systolic",
    "blood_pressure_diastolic",
    "waist_circumference_cm",
]

# Categorical features with no natural order. Their levels are sorted alphabetically.
NOMINAL = [
    "gender",
    "city",
    "family_history_diabetes",
    "diet_type",
    "smoking_status",
]

# Levels of the nominal features kept for modelling (city is dropped, see README).
# The FIRST level of each list is the reference level that k-1 one-hot coding
# drops; it is the most frequent level, so each dummy reads "compared with the
# usual patient".
NOMINAL_LEVELS = {
    "gender": ["Male", "Female", "Other"],
    "family_history_diabetes": ["No", "Yes"],
    "diet_type": ["Non-Vegetarian", "Vegetarian", "Pescatarian", "Vegan"],
    "smoking_status": ["Never", "Current", "Former"],
}

# Features removed before modelling (1.9: city has no signal of its own).
DROP_FOR_MODEL = ["city"]

# Right-skewed features that the optional log transform applies to (1.3).
LOG_FEATURES = ["fasting_blood_sugar", "hba1c_level"]

# Categorical features with a natural order, each listed lowest to highest.
ORDINAL = {
    "physical_activity_level": ["Sedentary", "Moderate", "Active"],
    "alcohol_consumption": ["Never", "Occasional", "Regular"],
    "income_bracket": ["Low", "Middle", "High"],
}

CATEGORICAL = NOMINAL + list(ORDINAL)
FEATURES = NUMERIC + CATEGORICAL  # the 17 features
