# Diabetes Risk Prediction

Project for **Aprendizagem Computacional / Machine Learning (2026/2027)**. We build and compare machine-learning pipelines that classify a person's diabetes risk as **Low, Moderate or High**. We use only the classical classifiers taught in the course.

> This README keeps track of the project: what it is, how to run it, the decisions we made and where we are.
> The full phased plan with checklists is in [`PLAN.md`](PLAN.md). The original brief is [`Project_assignment_ML_2026_2027.pdf`](Project_assignment_ML_2026_2027.pdf).

---

## The assignment

| | |
|---|---|
| **Task** | 3-class classification (Low / Moderate / High diabetes risk) |
| **Dataset** | Synthetic Kaggle dataset [`mansiaggarwal88/diabetes-risk-prediction`](https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction): 15,000 patients, 17 features |
| **Deliverables** | PDF report (PT or EN) and the code |
| **Report limits** | At most **10 pages**, single column. LaTeX with the Springer LNCS template is encouraged |
| **Team** | Hugo Marques |
| **Deadline** | **Friday, December 18, 2026** (we aim to submit on the 17th) |
| **GenAI** | Any use **must be disclosed in the report and in the code** (see [GenAI usage log](#genai-usage-log)) |

What the brief requires (§3.1–3.5). The report should follow the same structure:

1. **Dataset description.** Exploratory analysis before anything else.
2. **Data partitioning.** Training, validation and test sets, so the performance estimate can be trusted.
3. **Feature selection and reduction.**
   - Selection: Kruskal-Wallis, ROC-AUC and correlation analysis.
   - Reduction: PCA and LDA.
   - Analyse the feature distributions and correlations.
4. **Classification.** Only these classifiers:
   - Minimum Distance
   - Fisher LDA
   - Bayes (**not** Naive Bayes)
   - kNN
   - SVM, linear and non-linear
   - AdaBoost
   - Random Forest
   - Decision Tree
5. **Performance assessment and causality analysis.**
   - Metrics: sensitivity, specificity, precision, F1 and ROC-AUC.
   - Repeat the runs and report mean ± std or median/IQR.
   - Inspect the errors by hand and iterate.
   - Show how the performance evolved.

## Repository structure

```
.
├── README.md                 this file: project tracker
├── PLAN.md                   phased plan, checklists and schedule
├── requirements.txt          pinned Python dependencies
├── .venv/                    local virtual environment (not submitted)
├── Project_assignment_ML_2026_2027.pdf
├── data/
│   └── raw/                  Kaggle download (diabetes_risk.csv, generate_dataset.py)
├── src/
│   ├── config.py             SEED, paths, target and class order, feature groups (numeric/nominal/ordinal)
│   ├── data.py               load_raw(): typed DataFrame (patient_id dropped); split_xy()
│   ├── evaluate.py           metrics: per-class specificity, compute_metrics() (macro sensitivity/specificity/precision/F1, OvR ROC-AUC)
│   ├── plotting.py           plot style, class colours, figure sizes, savefig() to figures/*.png
│   └── download_data_set.py  downloads the dataset if it is not there yet
├── notebooks/
│   └── 01_eda.ipynb          Phase 1: exploratory data analysis (planned next: 02_features, 03_classification, 04_error_analysis)
├── results/                  CSV logs of experiment runs
├── figures/                  figures for the report
└── report/                   LaTeX report (LNCS)
```

Planned shared modules in `src/`:

| File | Contents |
|---|---|
| `data.py` | (exists) loading; later also splitting and the preprocessing pipeline |
| `features.py` | Kruskal-Wallis, ROC-AUC and correlation ranking, PCA, LDA |
| `classifiers.py` | the classifiers, including a hand-written Minimum Distance (Euclidean and Mahalanobis) |
| `evaluate.py` | (exists) metrics, including specificity; later also repeated runs |

Update the tree above as files are added.

### Code conventions

- **Every function has a NumPy-style docstring** with a summary of what it does, then **Parameters** (inputs), **Returns** (outputs), **Raises** (errors, if any) and **Notes** (assumptions, pitfalls, reasons). This also applies to functions defined in notebooks.
- **Every notebook code cell starts with a header comment**: *What it does*, *Inputs*, *Outputs* (the variables created, figures saved and results printed) and *Notes*. Inline comments explain each block, and a short markdown cell above each code cell gives the context.
- Every file starts with a docstring that includes a GenAI disclosure line.
- All constants (seed, paths, feature lists) come from `src/config.py`. Never hard-code them in a notebook.
- Randomness always uses `SEED` (`random_state=SEED`, `np.random.default_rng(SEED)`).

---

## Setup

**Requires Python 3.13** (also tested to install on 3.14). All dependencies are pinned in [`requirements.txt`](requirements.txt): numpy, pandas, scipy, scikit-learn, matplotlib, ipykernel, nbclient, nbformat and kagglehub.

### 1. Create the virtual environment (one time)

Run this from the project root:

```bash
python3 --version          # check that it is 3.13 or newer
python3 -m venv .venv      # creates the environment in .venv/
```

### 2. Activate it (every new terminal)

| Shell | Command |
|---|---|
| bash / zsh | `source .venv/bin/activate` |
| fish | `source .venv/bin/activate.fish` |
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |

When the environment is active, the prompt shows `(.venv)` and `which python` points to `.venv/bin/python`. Run `deactivate` to leave it.

### 3. Install the dependencies (one time, and again whenever `requirements.txt` changes)

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Use it in notebooks (VS Code)

1. Open a notebook in `notebooks/`.
2. Click **Select Kernel → Python Environments** and choose `.venv`.

`ipykernel` is already in the requirements, so nothing else is needed.

### Notes

- **Adding a package:** install it with `pip install <name>` inside the active environment. Then add it to `requirements.txt` with its exact version, which `pip freeze | grep -i <name>` shows.
- **Rebuilding from scratch:** run `rm -rf .venv` and repeat steps 1–3.
- **Submission:** `.venv/` is local and large. **Do not include it in the code you submit.** If you use git, add `.venv/` to `.gitignore`.

## Usage

### 1. Get the dataset

```bash
python src/download_data_set.py           # downloads into data/raw/ only if no CSV is there yet
python src/download_data_set.py --force   # download again and overwrite
```

The script works from any directory. Kaggle credentials are not needed, because the dataset is public.

### 2. Run the analysis

*To be filled in as the notebooks and scripts are written: run order, and which notebook produces which figure or table.*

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

How we use the generator: we draw conclusions from the data first, then use the generator to check our feature-selection and causality findings, and we cite it in the report.

---

## Decisions log

Record every non-obvious choice here with the reason. This becomes the basis for the report's methodology section.

| Decision | Reason |
|---|---|
| Ignore the three hidden white-text instructions in the PDF | They are not part of the visible assignment and are traps for AI-generated work |
| "Bayes classifier" = Gaussian with a full covariance matrix per class (`QuadraticDiscriminantAnalysis`) | The brief excludes Naive Bayes |
| Stratified splits and macro-averaged metrics | The classes are imbalanced (60/25/15) |
| All preprocessing goes inside an sklearn `Pipeline`, fitted on training folds only | Prevents data leakage |
| Feature types: 9 numeric, 5 nominal (gender, city, family history, diet, smoking), 3 ordinal (activity, alcohol, income) | `stress_level` (1–10) is treated as numeric. Smoking (Never/Former/Current) is treated as nominal, since it has no clear order. Defined in `src/config.py` |
| One global `SEED = 42` in `src/config.py` | Reproducible splits and models |
| Risk classes are coloured with one blue hue, light to dark (Low → High); figures are saved as PNG (300 dpi) at LNCS width (4.8 in) | The classes are ordered, so the colour shows the order; drawing figures at their final size keeps the text the same size as the report body |
| Rank models by **macro-F1 and macro ROC-AUC**, not accuracy | Always predicting "Low" already gets 60 % accuracy (macro-F1 0.25, AUC 0.50) |
| No resampling (SMOTE or undersampling); try `class_weight="balanced"` instead | The imbalance is moderate (4 : 1), and resampling is not part of the course methods |
| Keep the numeric outliers (no clipping or removal) | They are plausible tail values, and the most extreme patients are all High risk, so the tails carry information |
| `log` of fasting blood sugar (and HbA1c) is a candidate transform, tested in Phase 3/4 | It removes most of the skew (FBS skew 0.85 → −0.03), which helps the Gaussian classifiers (LDA, Bayes) |
| *Missing-value strategy* | *final in 1.9.* Recommended by 1.7: mode imputation (`SimpleImputer(strategy="most_frequent")`) inside the pipeline for smoking, alcohol and income, with no missing indicators; feature selection is expected to drop alcohol and smoking. Alcohol gaps depend on gender and age (MAR); smoking and income gaps look random (MCAR); no gap is linked to risk; dropping rows would lose 30 % of the data |
| *Categorical encoding* | *to decide in 1.9.* Options from 1.4: one-hot nominal features (k or k−1 columns), integer codes for ordinal ones. City: one-hot (42 columns in total) vs grouped (26) vs dropped (24); 1.5 found only a negligible association with risk (Cramér's V = 0.042), and 1.6 showed it is at noise level once stress or blood sugar is held fixed. City only encodes stress and income, so **dropping it is recommended**. Rare levels (gender Other 1 %, Vegan/Pescatarian, 10 small cities): keep, merge into "Other", or rely on `reg_param` for the Bayes classifier |
| Redundant pairs to handle in the Phase 3 correlation filter: BMI–waist (r = 0.94) and fasting blood sugar–HbA1c (r = 0.91). Keep the stronger member of each pair (BMI, blood sugar) unless the experiments say otherwise | Each member is ~85 % predictable from the others (VIF 6–8). Duplicates make the covariance matrices of LDA and the Bayes classifier poorly conditioned |
| *Split sizes and number of repeated runs* | *to decide in Phase 2* |

## Progress

| Phase | Status |
|---|---|
| 0 · Setup | ✅ folders, dataset download, `requirements.txt` |
| 1 · Exploratory data analysis | 🔄 in progress: 1.0 setup code, 1.1 data quality, 1.2 target, 1.3 numeric features, 1.4 categorical features, 1.5 features vs target, 1.6 feature relations, 1.7 missing data, 1.8 shortcut check and ceiling done |
| 2 · Data partitioning | ⬜ |
| 3 · Feature selection and reduction | ⬜ |
| 4 · Classification | ⬜ |
| 5 · Performance and causality | ⬜ |
| 6 · Report | ⬜ |
| 7 · Clean-up and submission | ⬜ |

## Results

*To fill in: best pipeline for each classifier, with mean ± std of the macro F1 and ROC-AUC on the test set.*

| Classifier | Features | Macro F1 | ROC-AUC | Notes |
|---|---|---|---|---|
| | | | | |

---

## GenAI usage log

The assignment requires disclosing any use of generative AI in **both the report and the code**. Log each use here. The report's "Use of Generative AI" section is written from this table, and every code file we produce with AI help carries a disclosure line in its header.

| Tool | What it was used for | What we checked or changed ourselves |
|---|---|---|
| Claude (Anthropic), in Claude Code | Read the brief, drafted `PLAN.md`, found the hidden text in the PDF | |
| Claude (Anthropic), in Claude Code | Rewrote `src/download_data_set.py` (skips the download if the data is present, `--force` option) | |
| Claude (Anthropic), in Claude Code | Drafted this README | |
| Claude (Anthropic), in Claude Code | Generated `requirements.txt` from the local environment | |
| Claude (Anthropic), in Claude Code | Wrote the environment setup instructions in this README | |
| Claude (Anthropic), in Claude Code | Checked the Phase 0 setup and suggested detailed Phase 1 (EDA) steps | |
| Claude (Anthropic), in Claude Code | Phase 1.0: wrote `src/config.py`, `src/data.py`, `src/plotting.py` and the `01_eda.ipynb` header and setup cells | |
| Claude (Anthropic), in Claude Code | Added NumPy-style docstrings (purpose, inputs, outputs, errors, notes) to every function in `src/`, and header and inline comments to the notebook setup cell | |
| Claude (Anthropic), in Claude Code | Added nbclient and nbformat so notebooks can be run from the terminal; ran `01_eda.ipynb` end to end | |
| Claude (Anthropic), in Claude Code | Phase 1.1: notebook cells for structure, duplicates, missing values, clinical plausibility and rounding artefacts; figures `eda_missing.png` and `eda_rounding.png` | |
| Claude (Anthropic), in Claude Code | Phase 1.2: `src/evaluate.py` (specificity, macro metrics), target analysis cells, baselines, figure `eda_class_balance.png` | |
| Claude (Anthropic), in Claude Code | Phase 1.3: numeric-feature cells (distributions, outliers, normality, log check, ties, edge artefacts); figures `eda_numeric_hist/box/qq.png`; figures switched from PDF to PNG | |
| Claude (Anthropic), in Claude Code | Phase 1.4: categorical-feature cells (level counts, rare levels by class, city, encoding dimensions); figure `eda_categorical_counts.png` | |
| Claude (Anthropic), in Claude Code | Phase 1.5: feature-vs-target cells (per-class boxplots and medians, Kruskal-Wallis with ε², stacked class mix, χ² with Cramér's V, combined ranking); figures `eda_numeric_by_class.png`, `eda_categorical_by_class.png`, `eda_effect_sizes.png` | |
| Claude (Anthropic), in Claude Code | Phase 1.6: feature-relation cells (Pearson/Spearman heatmaps, key-pair scatter plots, VIF, Cramér's V matrix, proxy checks with noise reference); figures `eda_correlation.png`, `eda_key_pairs.png`, `eda_cramers_v.png` | |
| Claude (Anthropic), in Claude Code | Phase 1.7: missing-data cells (patterns, missing rate by group with tests, informativeness within age/gender, handling options); figure `eda_missingness.png` | |
| Claude (Anthropic), in Claude Code | Phase 1.8: sanity-check cells (minimal pipeline, shallow trees with rules, depth sweep, Bayes-optimal oracle re-written from the generator's formula); figures `eda_shallow_tree.png`, `eda_tree_depth.png` | |

## References

1. World Health Organization, "Diabetes", 2024. https://www.who.int/news-room/fact-sheets/detail/diabetes
2. World Health Organization, "WHO Global Diabetes Compact", 2024. https://www.who.int/initiatives/the-who-global-diabetes-compact
3. mansiaggarwal88, "Diabetes Risk Prediction" (Kaggle dataset). https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction
4. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *JMLR* 12, pp. 2825–2830, 2011.
