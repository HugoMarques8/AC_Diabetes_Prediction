# Diabetes Risk Prediction

Project for **Aprendizagem Computacional / Machine Learning (2026/2027)**. We build and compare machine-learning pipelines that classify a person's diabetes risk as **Low, Moderate or High**, using only the classical classifiers taught in the course.

> The report is `report/HugoMarquesAC2627.pdf`. This README explains how the code is organised, how to reproduce every result and figure, and the main decisions and results.

---

## The assignment

| | |
|---|---|
| **Task** | 3-class classification (Low / Moderate / High diabetes risk) |
| **Dataset** | Synthetic Kaggle dataset [`mansiaggarwal88/diabetes-risk-prediction`](https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction): 15,000 patients, 17 features |
| **Deliverables** | PDF report and the code |
| **Author** | Hugo Marques |
| **GenAI** | Any use must be disclosed in the report and in the code (see [GenAI use](#genai-use)) |

What the brief asks for, and where it is done:

| Brief (§) | Topic | Notebook | Report section |
|---|---|---|---|
| 3.1 | Dataset description and exploratory analysis | `01_eda.ipynb` | 2 |
| 3.2 | Training / validation / test partitioning | `02_partitioning.ipynb` | 3 |
| 3.3 | Feature selection (Kruskal-Wallis, ROC-AUC, correlation) and reduction (PCA, LDA) | `03_features.ipynb` | 4 |
| 3.4 | Classification: Minimum Distance, Fisher LDA, Bayes (not Naive), kNN, linear and non-linear SVM, AdaBoost, Random Forest, Decision Tree | `04_classification.ipynb` | 5 |
| 3.5 | Performance (sensitivity, specificity, precision, F1, ROC-AUC over repeated runs), error analysis, iterations, causality, final test | `05_performance.ipynb` | 6 |

## Repository structure

```
.
├── README.md                 this file
├── requirements.txt          pinned Python dependencies
├── data/
│   ├── raw/                  Kaggle download (not included: run src/download_data_set.py)
│   └── splits/holdout.csv    rows of the fixed hold-out test set (row number + label)
├── src/
│   ├── config.py             SEED, paths, split constants, target and class order, feature groups and levels
│   ├── data.py               load_raw(): typed DataFrame (patient_id dropped); split_xy()
│   ├── split.py              make_holdout() / load_holdout(): the fixed stratified 20 % test set
│   ├── preprocess.py         build_preprocessor() (17 features -> 20 columns), make_model_pipeline()
│   ├── features.py           kruskal_scores(), auc_scores(), SelectTopK, CorrelationFilter, ProductFeatures
│   ├── classifiers.py        MinimumDistanceClassifier (Euclidean / Mahalanobis, written by hand), WeightedDecision
│   ├── tuning.py             tune() (grid search over hyperparameters and feature set, then 50-split CV), nested_cv(), load_tuned()
│   ├── evaluate.py           metrics (compute_metrics, per_class_metrics, specificity) and protocol: repeated_cv() 5x10, repeated_cv_per_class(), corrected_paired_ttest(), evaluate_holdout()
│   ├── oracle.py             the generator's risk formula (read, never run): risk_score(), cut_points(), oracle_proba()
│   ├── plotting.py           plot style, colours, figure sizes, savefig() to figures/*.png
│   └── download_data_set.py  downloads the dataset if it is not there yet
├── notebooks/
│   ├── 01_eda.ipynb          exploratory data analysis
│   ├── 02_partitioning.ipynb hold-out split, preprocessing pipeline, evaluation protocol
│   ├── 03_features.ipynb     feature ranking, selection and reduction
│   ├── 04_classification.ipynb tuning and comparison of the 9 classifiers
│   └── 05_performance.ipynb  per-class performance, error analysis, iterations, causality, hold-out test
├── results/                  saved results of every experiment (p3_*: feature-set grid; p4_*: tuning searches and tuned models; p5_*: per-class runs, iterations, hold-out test)
├── figures/                  every figure (PNG), including those in the report
└── report/HugoMarquesAC2627.pdf  the report
```

Notebook sections are numbered by phase (1.x in notebook 01, ..., 5.x in notebook 05); references such as "(3.4)" below point to those sections.

### Code conventions

- **Every function has a NumPy-style docstring** (summary, Parameters, Returns, Raises when it raises, Notes), including the functions defined in notebooks.
- **Every notebook code cell starts with a header comment** (*What it does*, *Inputs*, *Outputs*, *Notes*), and a markdown cell above it gives the context.
- Every file starts with a docstring that includes a GenAI disclosure line.
- All constants (seed, paths, feature lists) come from `src/config.py`.
- Randomness always uses `SEED = 42` (`random_state=SEED`, `np.random.default_rng(SEED)`), so every run gives the same numbers.

---

## Setup

**Requires Python 3.13.** All dependencies are pinned in [`requirements.txt`](requirements.txt): numpy, pandas, scipy, scikit-learn, matplotlib, ipykernel, nbclient, nbformat and kagglehub.

From the project root:

```bash
python3 -m venv .venv                  # create the environment (one time)
source .venv/bin/activate              # bash/zsh; fish: .venv/bin/activate.fish; PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

To use the environment in VS Code or Jupyter, select `.venv` as the notebook kernel (`ipykernel` is already installed).

## How to reproduce the results

### 1. Get the dataset

```bash
python src/download_data_set.py           # downloads into data/raw/ (only if no CSV is there yet)
python src/download_data_set.py --force   # download again and overwrite
```

The dataset is public, so no Kaggle credentials are needed. The hold-out split is already in `data/splits/holdout.csv`; `python -m src.split` recreates it only if the file is missing, and `load_holdout()` checks that its labels still match the data.

### 2. Run the notebooks, in order

Run each notebook top to bottom (**Run All**): `01_eda` → `02_partitioning` → `03_features` → `04_classification` → `05_performance`. Each one writes its figures to `figures/` (prefixes `eda_`, `split_`, `feat_`, `clf_`, `perf_`). To run one from the terminal instead:

```bash
python -c "import nbformat, nbclient; p='notebooks/01_eda.ipynb'; nb=nbformat.read(p, 4); nbclient.NotebookClient(nb, record_timing=False, resources={'metadata': {'path': 'notebooks'}}).execute(); nbformat.write(nb, p)"
```

**Saved results.** The expensive experiments save their per-split scores in `results/`, and a notebook reads those files instead of recomputing them. With the included `results/`, all five notebooks run in about **6 minutes** (01: 16 s, 02: 19 s, 03: 1.3 min, 04: 47 s, 05: 3.5 min). To recompute everything from scratch, delete the files in `results/` first; the feature-set grid (03), the tuning searches (04) and the bootstrap (05) then take **several hours** in total. Because all randomness is seeded, the recomputed numbers are the same.

---

## Dataset notes

`data/raw/diabetes_risk.csv` has 15,000 rows and 19 columns: an ID, 17 features and the target.

| Column | Type | Values / range | Notes |
|---|---|---|---|
| `patient_id` | int | 1–15000 | **drop**: identifier |
| `age` | int | 18–80 | |
| `gender` | cat | Male, Female, Other (1 %) | |
| `city` | cat | 18 Indian cities | linked to income and stress |
| `bmi` | float | 15.0–40.8 | |
| `family_history_diabetes` | cat | Yes, No | |
| `physical_activity_level` | cat | Sedentary, Moderate, Active | ordinal |
| `diet_type` | cat | Vegetarian, Non-Vegetarian, Vegan, Pescatarian | |
| `smoking_status` | cat | Never, Former, Current | 3.1 % missing |
| `alcohol_consumption` | cat | Never, Occasional, Regular | **25.3 % missing**, more often for women and people over 60 |
| `hours_sleep_per_night` | float | 3.0–12.0 | clusters at whole and half hours |
| `stress_level` | int | 1–10 | |
| `fasting_blood_sugar` | int | 72–400 | long right tail |
| `hba1c_level` | float | 4.8–13.4 | r = 0.91 with fasting_blood_sugar |
| `blood_pressure_systolic` | int | 80–200 | values often rounded to 10 or to even numbers |
| `blood_pressure_diastolic` | int | 50–120 | values often rounded to 10 or to even numbers |
| `waist_circumference_cm` | float | 73.2–148.2 | r = 0.94 with bmi |
| `income_bracket` | cat | Low, Middle, High | 3.1 % missing; ordinal |
| **`diabetes_risk`** | **target** | **Low 60 %, Moderate 25 %, High 15 %** | imbalanced, so use stratified splits and macro metrics |

**Generator script.** `data/raw/generate_dataset.py` came with the download and shows how the data was made. The label is drawn from:
- a logistic model on only **age, bmi, family_history_diabetes, hba1c_level and fasting_blood_sugar**,
- plus the interaction terms age×bmi and hba1c×fbs,
- plus Gaussian noise with standard deviation 1.5.

The cut-offs are the 60th and 85th percentiles. Every other feature has no direct effect on the label, though some are linked indirectly (for example stress → blood sugar, and activity → BMI). The random noise means no classifier can reach close to 100 %.

How we use the generator: we drew conclusions from the data first, then used the generator (read, never run) to check the feature-selection, error-analysis and causality findings.

### EDA summary (notebook 01, report Sect. 2)

1. 15,000 synthetic patients, 17 features (9 numeric, 5 nominal, 3 ordinal); values are not clinically realistic, so results describe this dataset only.
2. Classes 60 / 25 / 15 % (4 : 1); "always Low" gets 60 % accuracy but macro-F1 0.25, so models are ranked by macro-F1 and macro ROC-AUC.
3. The signal sits in fasting blood sugar (ε² 0.54) and HbA1c (0.52); age, BMI and waist are medium (0.07–0.09); family history is the only clearly linked categorical feature (V 0.16).
4. BMI–waist (r 0.94) and blood sugar–HbA1c (0.91) are near duplicates; activity is a BMI proxy and city only encodes stress and income (dropped).
5. Blood sugar and HbA1c are right-skewed (log transform to test); outliers are kept; generation artefacts (clipping, rounding, a blood-sugar gap at 120).
6. Missing: alcohol 25 % (MAR on gender and age), smoking and income 3 % (MCAR); not linked to risk; most-frequent imputation.
7. No leakage; a two-split tree on blood sugar reaches macro-F1 0.69, and the Bayes-optimal ceiling is 0.747 (AUC 0.917), so models will differ by a few points.
8. These conclusions match the generator script on 11 of 13 aspects (one partly, one missed: waist +5 cm for men).

### Feature selection summary (notebook 03, report Sect. 4)

1. Kruskal-Wallis and per-feature ROC-AUC agree (ρ = 0.99): blood sugar and HbA1c dominate, 8 of 20 columns show no class difference, and the top 5 is identical in all 50 training folds.
2. The correlation filter (|r| > 0.9) improves covariance conditioning tenfold but costs LDA/QDA 0.02 macro-F1, because HbA1c's part not shared with blood sugar is informative.
3. PCA spreads the variance (95 % needs 17 components, Kaiser keeps 8); only 3 components separate the classes and PCA is never the best set.
4. LDA's first direction holds 98.7 % of the class separation and matches the generator's risk score; LDA-2 is the best or tied-best set for 8 of 9 classifiers.
5. 3–4 columns (blood sugar, HbA1c, age, BMI) reach the best score of most classifiers; removing useless columns helps kNN most (+0.074).
6. Best of this phase: QDA on LDA-2, macro-F1 0.745 ± 0.009, ROC-AUC 0.916.

### Performance summary (notebook 05, report Sect. 6)

1. Seven of nine tuned pipelines tie at macro-F1 ≈ 0.74–0.75 (ROC-AUC 0.89–0.92) in CV and on the test set; Fisher LDA and Minimum Distance are about 0.015 lower (significant in both). All test values lie within CV mean ± 2 std.
2. Final model: Decision Tree on LDA-2 (depth 3), test macro-F1 0.743 [0.726–0.763], ROC-AUC 0.906; two cut points on one risk score (about FBS 172 / HbA1c 7.0 % and FBS 207 / HbA1c 7.7 %). Bayes (QDA) on LDA-2 when a risk ranking is needed (test ROC-AUC 0.913).
3. Moderate is the hard class (F1 ≈ 0.60, ROC-AUC 0.77–0.85); errors are only between neighbouring classes (4 of 3,000 test patients confused between Low and High); models differ mainly in where they put the boundaries.
4. The errors are label noise: 89 % of the tree's errors are also oracle errors, the tied models miss the same patients, and their features are ordinary; the macro-F1 ceiling is about 0.75 and the tree is 0.003 below it on the test set.
5. Eleven logged iterations (log transform, missing indicators, LD1 only, products, decision weights) tie or are worse; none adopted. The decision that mattered over the project was the LDA-2 feature set.
6. All models use the generator's five causes (FBS, HbA1c, age, BMI, family history); waist and blood pressure are associated proxies with no effect, stress and activity act only through BMI and FBS. Verifiable only because the data are synthetic; importance is predictive, not causal.

---

## Decisions log

The non-obvious choices, with the reason for each (numbers in the reasons refer to notebook sections).

| Decision | Reason |
|---|---|
| "Bayes classifier" = Gaussian with a full covariance matrix per class (`QuadraticDiscriminantAnalysis`) | The brief excludes Naive Bayes |
| Stratified splits and macro-averaged metrics | The classes are imbalanced (60/25/15) |
| All preprocessing goes inside an sklearn `Pipeline`, fitted on training folds only | Prevents data leakage |
| Feature types: 9 numeric, 5 nominal (gender, city, family history, diet, smoking), 3 ordinal (activity, alcohol, income) | `stress_level` (1–10) is treated as numeric. Smoking (Never/Former/Current) is treated as nominal, since it has no clear order. Defined in `src/config.py` |
| One global `SEED = 42` in `src/config.py` | Reproducible splits and models |
| Risk classes are coloured with one blue hue, light to dark (Low → High); figures are saved as PNG (300 dpi) at LNCS width (4.8 in) | The classes are ordered, so the colour shows the order; drawing figures at their final size keeps the text the same size as the report body |
| Rank models by **macro-F1 and macro ROC-AUC**, not accuracy | Always predicting "Low" already gets 60 % accuracy (macro-F1 0.25, AUC 0.50) |
| No resampling (SMOTE or undersampling); try `class_weight="balanced"` instead | The imbalance is moderate (4 : 1), and resampling is not part of the course methods |
| Keep the numeric outliers (no clipping or removal) | They are plausible tail values, and the most extreme patients are all High risk, so the tails carry information |
| `log` of fasting blood sugar (and HbA1c) is a candidate transform, tested in 5.3 (no gain, not adopted) | It removes most of the skew (FBS skew 0.85 → −0.03), which helps the Gaussian classifiers (LDA, Bayes) |
| Missing values: most-frequent imputation (`SimpleImputer`) inside the pipeline, no missing flags | 1.7: alcohol gaps depend on gender and age (MAR), smoking and income gaps are random (MCAR); no gap is linked to risk; dropping rows would lose 30 % of the data. Matches the generator |
| Ordinal features (activity, alcohol, income): integer codes in their natural order. Nominal features (gender, diet, smoking, family history): one-hot with *k − 1* columns | Keeps the order in one column; one-hot avoids a fake order, and dropping one level avoids collinear columns that make the LDA and Bayes covariance matrices singular |
| Drop `city` | No signal of its own (Cramér's V vs risk at noise level once stress or blood sugar is held fixed); it only encodes stress and income (1.6), as the generator confirms; it would cost 17 columns. Final encoding: **20 model columns** |
| Keep rare levels (gender Other 1 %, Vegan, Pescatarian) | Merging hides real levels; if the Bayes classifier is unstable, use its `reg_param` |
| Scaling: `StandardScaler` inside the pipeline | Minimum Distance, kNN and SVM depend on distances; harmless for trees |
| Correlation filter (\|r\| > 0.9, keep the better-ranked column) is **not** used by default; it is kept only as one feature set in the Phase 3 grid. Waist can be dropped at no cost; HbA1c must stay | 3.2: the filter drops HbA1c and waist; it improves covariance conditioning tenfold but costs LDA and QDA about 0.02 macro-F1 (p < 0.001). Dropping waist alone changes nothing; dropping HbA1c alone causes the whole loss, because its part not shared with blood sugar carries label information (it enters the generator's score directly) |
| PCA runs on the 20 scaled columns, re-fitted in each training fold; k is compared by the 95 %-variance rule (k = 17) and Kaiser (k = 8), and over the full range in 3.5 | 3.3: the variance is spread out (PC1 16.5 %), only PC1–PC3 separate the classes, and LDA on PCA-8 is not measurably worse than on all 20 columns (−0.003, p = 0.53) |
| LDA reduction to 2 components (C − 1) is a candidate feature set for every classifier in Phase 4, re-fitted in each training fold | 3.4: LD1 carries 98.7 % of the class separation and matches the generator's risk score; on LDA-2, kNN (k = 15) improves from 0.640 to 0.728 macro-F1 and QDA from 0.711 to 0.745 (both p < 0.001) |
| Phase 4 tunes every classifier on three feature sets: all 20 columns, Kruskal-Wallis top-k (k tuned, 2–8) and LDA-2. ROC-AUC top-k, PCA-k and the correlation filter are not carried forward | 3.5/3.6: for every classifier the best set (within the 0.01 tie threshold) is one of these three; AUC top-k selects the same columns as KW; PCA is never better than KW top-k; the correlation filter is always worse than all 20 columns |
| Tuning protocol (option A): one `GridSearchCV` (stratified 5-fold, seed SEED + 1, macro-F1) over hyperparameters and feature set on the development set, then the best configuration is scored on the 50 standard splits; fully nested CV is run on fast classifiers to measure the optimism | Nested CV for every classifier would cost about 50 times more; the hold-out test (Phase 5) gives the final unbiased estimate. 4.1/4.2: nested CV shows no measurable optimism for Minimum Distance (+0.0001, p = 0.96, 18 configurations) or QDA (+0.0001, p = 0.76, 126 configurations), so no further nested runs |
| Minimum Distance scores for ROC-AUC are softmax(−d²/2) per patient, not −d² | −d² contains a per-patient term that is equal for all classes and scrambles the ranking (AUC 0.735 instead of 0.908); the softmax is the class posterior of Gaussian classes with equal priors, and predictions do not change |
| Hold-out test set: stratified 20 % (3,000 rows), `SEED`, saved in `data/splits/holdout.csv` and used only once, in Phase 5. Development set: the other 80 %, evaluated by stratified 5-fold CV repeated 10 times (50 splits) | One fixed test set gives an unbiased final estimate; repeated CV gives mean ± std and median [IQR] for comparing models without touching the test set. Checked in 2.1: same class mix, missing rates and feature distributions in both parts |
| Compare models with the Nadeau–Bengio corrected paired t-test on the same 50 CV splits (macro-F1, ROC-AUC); a difference below ~0.01 macro-F1 or with p ≥ 0.05 is a tie, and between tied models the simpler one is preferred | 2.4: one model's macro-F1 varies by ±0.012 across splits, and the smallest significant difference is 0.009–0.013; a plain t-test over overlapping folds is far too optimistic (t ≈ 7–9 instead of 2–2.5) |
| Feature selection works on the 20 model columns (each one-hot column ranked on its own), and every selector is an sklearn step re-fitted inside each training fold | Simple and fits the pipeline; fitting selectors on all the development rows would let validation rows choose the features (selection bias) |
| Per-feature ROC-AUC is one-vs-rest per class, folded to max(AUC, 1 − AUC), then averaged | A feature with high values for low risk separates the classes just as well; without folding it would look useless |
| Linear SVM uses one-vs-one (`SVC`, linear kernel), not one-vs-rest (`LinearSVC`) | One-vs-rest cannot separate the middle class (Moderate recall 38 %); one-vs-one: macro-F1 +0.050, p < 0.001 (4.4) |
| Preferred model: Decision Tree on LDA-2 (depth 3); Bayes (QDA) on LDA-2 when probability rankings matter. All nine tuned pipelines go to the single hold-out evaluation in Phase 5 | 4.6: seven classifiers tie on macro-F1 (within 0.005, p ≥ 0.06) at the oracle ceiling; among tied models the simplest is preferred; QDA has the best ROC-AUC (0.916) |
| No Phase 5.3 change is adopted; the Phase 4 tuned pipelines are final | 5.3: log transform, missing indicators, LD1 only, product features and decision weights all tie with the tuned tree and QDA (within ± 0.004, p ≥ 0.16), and products are worse for QDA (−0.015); the errors are label noise (5.2), and by the tie rule the simpler pipeline is kept |

## Progress

| Phase | Status |
|---|---|
| 0 · Setup | ✅ folders, dataset download, `requirements.txt` |
| 1 · Exploratory data analysis | ✅ data quality, target, numeric and categorical features, features vs target, feature relations, missing data, shortcut check and ceiling, conclusions (`notebooks/01_eda.ipynb`) |
| 2 · Data partitioning | ✅ hold-out split, preprocessing pipeline, evaluation protocol, variance of CV scores (`notebooks/02_partitioning.ipynb`) |
| 3 · Feature selection and reduction | ✅ ranking (KW, ROC-AUC), correlation filter, PCA, LDA-2, 330-configuration grid, conclusions (`notebooks/03_features.ipynb`) |
| 4 · Classification | ✅ tuning framework, Minimum Distance, LDA, Bayes (QDA), kNN, linear and RBF SVM, Decision Tree, Random Forest, AdaBoost, comparison of the nine (`notebooks/04_classification.ipynb`) |
| 5 · Performance and causality | ✅ per-class performance across runs, error analysis, iterations, causality and interpretation, hold-out evaluation, conclusions (`notebooks/05_performance.ipynb`) |
| 6 · Report | ✅ LNCS report, 10 pages of text plus references (`report/HugoMarquesAC2627.pdf`) |
| 7 · Clean-up and submission | 🔄 in progress: 7.1 code audit and clean-up, 7.2 final README, 7.3 report proofread done |

## Results

Tuned pipelines (Phase 4), scored on the 50 development splits as mean ± std. Ties use the corrected paired t-test against the best model, with the 0.01 / p ≥ 0.05 rule. Test columns: each pipeline fitted once on all 12,000 development rows and scored on the 3,000 hold-out patients (Phase 5.5); bootstrap 95 % intervals are about ± 0.018 for macro-F1 and ± 0.008 for ROC-AUC.

| Classifier | Features | Key hyperparameters | CV macro-F1 | CV ROC-AUC | Test macro-F1 | Test ROC-AUC | Notes |
|---|---|---|---|---|---|---|---|
| Decision Tree | LDA-2 | depth 3, Gini | **0.746 ± 0.010** | 0.909 ± 0.004 | 0.743 | 0.906 | preferred model: simplest of the tied, thresholds on LD1 |
| AdaBoost (SAMME) | LDA-2 | trees of depth 2, learning rate 0.5, 50 rounds | 0.746 ± 0.010 | 0.906 ± 0.005 | 0.743 | 0.901 | tie; on LDA-2 equal to its first tree |
| Bayes (QDA) | LDA-2 | class-share priors, reg_param 0.001 | 0.745 ± 0.009 | **0.916 ± 0.004** | 0.743 | 0.913 | tie; best ROC-AUC |
| Random Forest | all 20 | 300 trees, no depth limit, max_features 0.5, leaf ≥ 5, balanced | 0.744 ± 0.009 | 0.912 ± 0.005 | 0.736 | 0.907 | tie; highest sensitivity (0.747) |
| Linear SVM (one-vs-one) | LDA-2 | C 10 | 0.744 ± 0.009 | 0.889 ± 0.008 | 0.741 | 0.889 | tie on F1; lower AUC |
| RBF SVM | LDA-2 | C 10, γ 0.001 | 0.743 ± 0.009 | 0.900 ± 0.004 | 0.741 | 0.898 | tie on F1; lower AUC |
| kNN | LDA-2 | 81 neighbours, Manhattan, uniform | 0.741 ± 0.010 | 0.915 ± 0.004 | 0.738 | 0.914 | tie |
| Fisher LDA | all 20 | equal priors, Ledoit-Wolf shrinkage | 0.731 ± 0.009 | 0.907 ± 0.004 | 0.730 | 0.906 | significantly worse F1 (−0.015, p = 0.003) |
| Minimum Distance | KW top-8 | Mahalanobis | 0.729 ± 0.008 | 0.908 ± 0.004 | 0.728 | 0.908 | significantly worse F1 (−0.017, p < 0.001) |

Reference: the Bayes-optimal oracle (generator formula, 1.8) gives about 0.747 macro-F1 and 0.917 ROC-AUC on the development set, and 0.746 and 0.917 on the test set.

**Final model: Decision Tree on LDA-2** (depth 3), test macro-F1 0.743 [0.726–0.763], ROC-AUC 0.906 [0.898–0.914], accuracy 0.788; Bayes (QDA) on LDA-2 when a risk ranking is needed (test ROC-AUC 0.913).

---

## GenAI use

This project was developed with the help of Claude (Anthropic), used through Claude Code. The use is disclosed in the report's "Use of Generative AI" section and in a GenAI disclosure line at the top of every code file and notebook.

## References

1. World Health Organization, "Diabetes", 2024. https://www.who.int/news-room/fact-sheets/detail/diabetes
2. World Health Organization, "WHO Global Diabetes Compact", 2024. https://www.who.int/initiatives/the-who-global-diabetes-compact
3. mansiaggarwal88, "Diabetes Risk Prediction" (Kaggle dataset). https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction
4. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *JMLR* 12, pp. 2825–2830, 2011.
5. C. Nadeau and Y. Bengio, "Inference for the Generalization Error", *Machine Learning* 52(3), pp. 239–281, 2003.
