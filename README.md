# Heart Disease Risk Prediction (CardioScreen)

An end-to-end machine learning project for clinical heart disease risk screening—covering leakage-free preprocessing, interactive exploratory data analysis, nested cross-validation model selection with recall-targeted decision thresholds, a serialized inference pipeline, and two interactive web interfaces (**Flask** and **Streamlit**).

**Live App (CardioScreen Flask):** [https://cardioscreen-ovp8.onrender.com/](https://cardioscreen-ovp8.onrender.com/) *(Hosted on Render Free tier — first load after inactivity may take ~30–60 seconds to wake up.)*

> **Medical Disclaimer:** This project is built for educational and decision-support purposes only. It is not a medical diagnosis and should not replace professional clinical evaluation.

---

## Table of Contents

- [Project Highlights](#project-highlights)
- [Dataset & Features](#dataset--features)
- [Machine Learning Pipeline](#machine-learning-pipeline)
  - [1. Preprocessing](#1-preprocessing)
  - [2. Exploratory Visualizations](#2-exploratory-visualizations)
  - [3. Model Selection with Nested Cross-Validation](#3-model-selection-with-nested-cross-validation)
  - [4. Selected Model, Calibration, Stability Check & Deployment](#4-selected-model-calibration-stability-check--deployment)
  - [5. Explanations with SHAP](#5-explanations-with-shap)
  - [6. Fairness Check (Sex & Age)](#6-fairness-check-sex--age)
- [Web Applications](#web-applications)
  - [Flask App (`flask_app.py` — CardioScreen)](#flask-app-flask_apppy--cardioscreen)
  - [Streamlit App (`app.py`)](#streamlit-app-apppy)
- [Project Structure](#project-structure)
- [Setup & Usage](#setup--usage)
  - [1. Environment Setup](#1-environment-setup)
  - [2. Run the Web Apps](#2-run-the-web-apps)
  - [3. Re-run the ML Pipeline Scripts](#3-re-run-the-ml-pipeline-scripts)

---

## Project Highlights

- **Clinical-Safety First:** Missing a true heart disease case (False Negative) carries far higher risk than flagging a healthy patient for follow-up (False Positive). Modeling therefore prioritizes **Recall**, **F2-score**, and a decision threshold tuned to catch **at least 97% of sick patients** over raw accuracy alone. Risk percentages are **calibrated**, so a shown "30% risk" means roughly 30% of such patients have heart disease.
- **Honest Model Selection:** Six models (Logistic Regression, SVM, Decision Tree, Random Forest, KNN, Gradient Boosting) are each tuned and thresholded inside **nested cross-validation** on the training set. The held-out test set is used only once, after the choice. A tuned **Random Forest** won.
- **Leakage-Free Pipeline:** Train/test splitting happens before imputation and scaling; zero-value cleaning, KNN imputation, scaling, ordinal + one-hot encoding, the Random Forest, and the decision threshold are bundled into a single `joblib` pipeline (`models/heart_disease_pipeline.joblib`), built from `models/selected_model.json` with no hand-copied settings.
- **Explainable Predictions:** every risk is broken down with exact SHAP values: risk points each input adds or removes versus a healthy reference person, adding up exactly to the risk shown.
- **Two Web Interfaces:**
  - **CardioScreen (Flask + Vanilla JS/HTML/CSS):** Single-patient risk assessment with live BPM heart animation, exact SHAP explanations for every prediction, bulk CSV upload (up to 5,000 rows), SQLite prediction history & CSV export, summary dashboard, and model diagnostics.
  - **Streamlit Dashboard (`app.py`):** 3-tab interactive app for single-patient prediction, bulk CSV scoring, and model comparison/feature importance exploration.

---

## Dataset & Features

Source dataset: [`heart.csv`](heart.csv) — **918 patient records**, **11 clinical input features**, **0 duplicate rows**, and a binary target (`HeartDisease`: `0` = No Disease [410 rows, 44.7%], `1` = Heart Disease [508 rows, 55.3%]).

| Feature | Type | Values / Range | Description |
| :--- | :--- | :--- | :--- |
| `Age` | Numeric | `20`–`100` (years) | Patient age |
| `Sex` | Categorical | `M`, `F` | Biological sex |
| `ChestPainType` | Categorical | `ATA`, `NAP`, `ASY`, `TA` | Atypical angina, Non-anginal pain, Asymptomatic, Typical angina |
| `RestingBP` | Numeric | mm Hg (`0` treated as missing) | Resting blood pressure (1 invalid `0` imputed via KNN) |
| `Cholesterol` | Numeric | mg/dL (`0` treated as missing) | Serum cholesterol (172 invalid `0`s imputed via KNN) |
| `FastingBS` | Binary | `0` (`<= 120 mg/dL`), `1` (`> 120 mg/dL`) | Fasting blood sugar indicator |
| `RestingECG` | Categorical | `Normal`, `ST`, `LVH` | Resting electrocardiogram result |
| `MaxHR` | Numeric | `50`–`220` (bpm) | Maximum heart rate achieved |
| `ExerciseAngina` | Categorical | `N`, `Y` | Exercise-induced angina |
| `Oldpeak` | Numeric | `-3.0`–`7.0` | ST depression induced by exercise relative to rest |
| `ST_Slope` | Categorical | `Up`, `Flat`, `Down` | Slope of peak-exercise ST segment |
| `HeartDisease` | Target | `0`, `1` | `0` = No Disease, `1` = Heart Disease |

---

## Machine Learning Pipeline

### 1. Preprocessing

Implemented in [`data_preprocessing.py`](data_preprocessing.py):

- **Stratified Split:** 80/20 split (`734` training rows, `184` test rows, `random_state=42`).
- **Invalid-Zero Handling:** Replaces physiologically invalid `0` values in `RestingBP` and `Cholesterol` with `NaN`.
- **No "cholesterol missing" flag, on purpose ([`cholesterol_indicator_check.py`](cholesterol_indicator_check.py)):** all 172 missing cholesterol values come from one contiguous block of rows (one or two source hospitals), whose patients have heart disease 88% of the time vs 48% overall. A missing-value indicator raised ROC-AUC by only +0.004, all of it from recognising that hospital (+0.0004 for patients whose cholesterol was measured), and it made a patient who simply leaves cholesterol blank jump from 25% to 37% risk. That is shortcut learning, so it was rejected; missing values are KNN-imputed instead (25.0% for the same patient).
- **Numeric Pipeline:** `StandardScaler` followed by `KNNImputer(n_neighbors=5)` fit strictly on the training split.
- **Binary & Categorical Encoding:** `SimpleImputer(strategy="most_frequent")` for `FastingBS`; `OrdinalEncoder` for binary or genuinely ordered categories (`Sex`, `ExerciseAngina`, `ST_Slope` Up < Flat < Down); `OneHotEncoder` for unordered categories (`ChestPainType`, `RestingECG`) so models do not learn a fake ranking between them. 16 model input columns in total.
- **Saved Artifacts:** `processed/train_processed.csv`, `processed/test_processed.csv`, and `processed/preprocessor.joblib`.

### 2. Exploratory Visualizations

Implemented in [`data_visualization.py`](data_visualization.py) (with initial exploration in [`heart_disease.ipynb`](heart_disease.ipynb)):

- Generates interactive Plotly HTML charts (and static PNG plots) inside `visualizations/`, covering target balance, numeric histograms, categorical vs. target comparisons, outlier boxplots, correlation heatmap, `Age` vs. `MaxHR` scatter, target correlation bar chart, clinical trends by age, sunburst breakdown, violin plots, and a combined `dashboard.html`.

### 3. Model Selection with Nested Cross-Validation

Implemented in [`model_selection.py`](model_selection.py) and documented in [`model_comparison_results.txt`](model_comparison_results.txt) and [`random_forest_selection_rationale.txt`](random_forest_selection_rationale.txt):

- **Outer loop:** 5 stratified folds of the 734 training patients; each fold is scored once by a model that never saw it.
- **Inner loop:** for each model, a 5-fold `GridSearchCV` over its own settings (scored by ROC-AUC), then a decision threshold picked from out-of-fold probabilities: the best F2-score among thresholds that catch **>= 97%** of sick patients.
- **Winner:** highest mean outer-fold F2-score. The test set plays no part in the choice.

| Model | F2 (mean ± std) | Recall | Specificity | ROC-AUC | Missed | False alarms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.927 ± 0.025** | 0.973 | **0.662** | **0.928** | 11 | **111** |
| Gradient Boosting | 0.920 ± 0.022 | 0.975 | 0.598 | 0.926 | 10 | 132 |
| Support Vector Machine | 0.917 ± 0.024 | **0.980** | 0.546 | 0.912 | **8** | 149 |
| Logistic Regression | 0.914 ± 0.023 | 0.973 | 0.564 | 0.913 | 11 | 143 |
| Decision Tree | 0.912 ± 0.022 | 0.968 | 0.576 | 0.914 | 13 | 139 |
| KNN Classifier | 0.911 ± 0.020 | 0.975 | 0.534 | 0.912 | 10 | 153 |

*Missed / False alarms are summed over all 734 training patients (406 sick, 328 healthy).*

**Selected Model:** Random Forest — best F2-score and best separation (ROC-AUC). At the same number of missed patients as Logistic Regression it raises 32 fewer false alarms. The lead over the SVM is within noise, so the choice rests on the false-alarm advantage rather than a large score gap.

**Gradient boosting was tested and not chosen.** scikit-learn's `HistGradientBoostingClassifier` (the LightGBM algorithm, no extra dependency) came second: it missed 1 fewer sick patient in total (10 vs 11) but raised 21 more false alarms (132 vs 111), with a lower F2 (0.920 vs 0.927) and similar ROC-AUC. Its search kept choosing the most heavily regularised settings (smallest trees, slowest learning rate), a sign that 734 patients are too few for boosting to outperform a well-tuned forest.

### 4. Selected Model, Calibration, Stability Check & Deployment

- **Final model** (`models/selected_model.json`): `RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5, max_features="sqrt")`, **sigmoid-calibrated** (`CalibratedClassifierCV(method="sigmoid", cv=5)`), with a **0.20** decision threshold (risk >= 20% -> flagged for follow-up).
- **Calibration ([`calibration_check.py`](calibration_check.py)):** checks whether a predicted "30% risk" really means ~30% of such patients have heart disease. On the training patients (5x5 repeated CV), the uncalibrated Random Forest overstated low risks (patients scored ~25% had a ~10% disease rate) and understated risks of 60–80%. Sigmoid calibration was chosen by Brier score:

  | Variant | Brier (train CV) | Calibration error (train CV) | Calibration error (test) | ROC-AUC (train CV) |
  | :--- | :---: | :---: | :---: | :---: |
  | Uncalibrated | 0.1072 | 0.045 | 0.073 | 0.924 |
  | **Sigmoid (chosen)** | **0.1059** | 0.036 | **0.052** | 0.923 |
  | Isotonic | 0.1061 | 0.026 | 0.059 | 0.921 |

  Isotonic has the smallest average gap but the worst log loss (overconfident at the extremes), so sigmoid is the safer choice. Reliability diagram: [`visualizations/calibration_curve.png`](visualizations/calibration_curve.png).
- **Threshold re-chosen after calibration:** calibration changes the probability scale, so the threshold was tuned again on each of 5 repeated-CV runs (>= 97% recall, best F2) and the median, **0.20**, was taken. On the training patients it catches **97.7%** of sick patients (the previous 0.33 threshold on uncalibrated scores caught 96.7%, just under target).
- **Held-out test set (184 patients, used once), with 95% confidence intervals ([`confidence_intervals.py`](confidence_intervals.py)):**

  | Metric | Value | 95% CI | Method |
  | :--- | :---: | :---: | :--- |
  | Recall (sick caught) | **95.1%** (97/102) | 89.0% – 97.9% | Wilson |
  | Specificity (healthy cleared) | **62.2%** (51/82) | 51.4% – 71.9% | Wilson |
  | Precision | 75.8% (97/128) | 67.7% – 82.4% | Wilson |
  | Accuracy | 80.4% (148/184) | 74.1% – 85.5% | Wilson |
  | F2-score | 0.905 | 0.865 – 0.940 | Bootstrap (2,000 resamples) |
  | ROC-AUC | 0.926 | 0.883 – 0.962 | Bootstrap (2,000 resamples) |

  With only 102 sick and 82 healthy test patients, one patient moves recall by ~1%, so the ranges are wide. Differences smaller than these ranges between models or versions should not be read as real improvements.
- **Stability Check ([`cross_validation.py`](cross_validation.py)):** refits the exact deployed settings in 5-fold, 10-fold, and 5x5 repeated stratified CV on all 918 patients (`models/cv_selected_*.csv`). Across 25 splits: mean Recall `0.973`, Specificity `0.629`, F2 `0.922`, ROC-AUC `0.926` — about 14 of 508 sick patients missed per pass (21 before calibration), at the cost of more false alarms (specificity 0.687 before).
- **Top predictors** (permutation importance, `models/permutation_importance.csv`): `ST_Slope`, `ChestPainType`, `Oldpeak`, `Sex`, `ExerciseAngina`.

### 5. Explanations with SHAP

Implemented in [`explanations.py`](explanations.py) (used by both apps for every prediction) and [`shap_analysis.py`](shap_analysis.py) (model-wide summary):

- **Exact Shapley values, no extra dependency.** The deployed model is a full pipeline (zero cleaning → KNN imputation → encoding → five calibrated forests averaged), which SHAP's tree explainers cannot see through. With 11 inputs there are only 2¹¹ = 2,048 input combinations, so the Shapley values are computed **exactly** on the calibrated risk the user sees.
- **What a patient sees:** a healthy reference person scores **3.6%**; each input adds or removes risk points, and **reference + all contributions = the patient's risk, exactly** (largest error over 184 test patients: 1e-16). Effects of inputs acting together are shared fairly — unlike the previous one-input-at-a-time method, whose numbers did not add up.
- **Example (58-year-old man, asymptomatic chest pain, flat ST slope):** 3.6% reference → ST slope +29.6, chest pain type +20.3, ST depression +8.5, max heart rate +7.6, exercise angina +7.3, sex +6.5, … = **95.8%**.
- **Across the 184 test patients** (mean |SHAP|, risk points): ST slope 18.2, chest pain type 11.9, sex 4.7, max heart rate 3.9, ST depression 3.8, exercise angina 3.5, age 1.8, fasting blood sugar 1.6, cholesterol 1.1, resting BP 1.0, resting ECG 0.5. Plot: [`visualizations/shap_summary.png`](visualizations/shap_summary.png).
- **Cost:** 2,048 model calls per explanation (~0.4–1.3 s locally). The what-if simulator skips the explanation, so sliders stay fast.

### 6. Fairness Check (Sex & Age)

Implemented in [`fairness_check.py`](fairness_check.py). The test set holds only 6 sick women, too few to judge, so every one of the 918 patients is scored 5 times by a copy of the deployed pipeline that never saw them (5x5 repeated CV; preprocessing and calibration refit in every fold). Ranges are 95% Wilson intervals.

| Group | Sick / healthy | Sick caught (recall) | Healthy cleared (specificity) | Predicted risk (avg) | Observed rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| All patients | 508 / 410 | 97.2% (95–98%) | 62.9% (58–68%) | 55.9% | 55.3% |
| Women | 50 / 143 | 95.2% (87–99%) | 64.5% (56–72%) | **34.5%** | **25.9%** |
| Men | 458 / 267 | 97.5% (96–99%) | 62.0% (56–68%) | 61.6% | 63.2% |
| Age < 45 | 58 / 120 | 97.9% (91–100%) | 79.3% (71–86%) | 33.4% | 32.6% |
| Age 45–54 | 139 / 154 | 96.7% (92–99%) | 68.6% (61–76%) | 49.5% | 47.4% |
| Age 55–64 | 239 / 105 | 97.0% (94–99%) | 45.5% (37–55%) | 68.5% | 69.5% |
| Age 65+ | 72 / 31 | 98.6% (93–100%) | **29.7%** (16–47%) | 70.8% | 69.9% |

Chart: [`visualizations/fairness_by_group.png`](visualizations/fairness_by_group.png). Findings and decisions:

- **Safety is equal across groups.** Recall is 95–99% everywhere and all ranges overlap. Women's 95.2% is the lowest point estimate but rests on only 50 sick women (range 87–99%); it should be monitored with more data.
- **Women's risk is over-estimated** by about 9 points on average (34.5% predicted vs 25.9% observed, outside the observed rate's 20–33% range). This errs on the side of caution. Recalibrating women separately would lower their percentages and therefore their catch rate — already the lowest, and tuned on just 50 sick women — so it was **not** done; it is disclosed instead.
- **Older patients carry most false alarms:** about 70% of healthy patients aged 65+ (and 55% aged 55–64) are flagged. Their risk percentages are accurate (70.8% predicted vs 69.9% observed), so the model is not biased against them: healthy older people genuinely show more risk signs on these tests. For screening this is acceptable, but it means more follow-up tests for older patients.
- Sex is a model input and a real clinical risk factor (SHAP: men get about +7 risk points); the check above confirms this does not translate into worse protection for either sex.
- **Deployment Pipeline ([`save_model.py`](save_model.py)):** reads `models/selected_model.json`, combines `replace_invalid_zeros`, `build_preprocessor()`, the calibrated Random Forest, and `FixedThresholdClassifier(threshold=0.20)` into [`models/heart_disease_pipeline.joblib`](models/heart_disease_pipeline.joblib) (~9 MB: five calibrated forests), so raw patient inputs (including `0` for unknown `RestingBP` or `Cholesterol`) can be scored directly. It also writes the test results and feature importance that both apps display.
- **Known limitations:** specificity is moderate (roughly 1 in 3 healthy patients is flagged for follow-up — the price of catching ~97% of sick patients); the data is 918 patients from 1980s hospital records, merged from five sources, with no external validation; women's risk is over-estimated by ~9 points and older patients get most false alarms (see section 6).

---

## Web Applications

### Flask App (`flask_app.py` — CardioScreen)

A full-stack Flask application serving [`templates/index.html`](templates/index.html) with [`static/style.css`](static/style.css) and [`static/script.js`](static/script.js).

- **Tabs & Features:**
  - **Assessment:** Interactive form with preset patient profiles (`Low-risk`, `Mixed`, `High-risk`), synchronized sliders, live heart-rate BPM animation, risk band (`Low risk`, `Elevated risk`, `High risk`), patient-specific SHAP explanation (risk points each input adds or removes versus a healthy reference person, adding up exactly to the shown risk), and tailored guidance.
  - **Bulk:** Upload a CSV (up to 5,000 rows; sample template provided via [`sample_patients_bulk.csv`](sample_patients_bulk.csv)) for batch risk scoring.
  - **Dashboard:** One dot per patient on the risk scale, a detail card, a highest-risk-first list, warning-sign comparison and risk level by age and sex, with filters. Shows saved predictions, or the 184 held-out test patients as clearly labelled examples.
  - **History:** SQLite-backed (`history.db`, auto-created at runtime) prediction log with individual deletion, clear-all, and CSV export.
  - **Model:** Displays the selected model and its settings, held-out test results, the nested cross-validation comparison of all 6 models, and permutation feature importance.
  - **Learn:** Clinical explanation of the input features.
- **API Endpoints:**
  - `GET /` — Web interface
  - `GET /api/health` — Service status & active classification threshold
  - `POST /api/predict` — Single-patient JSON prediction, explanation, and optional history persistence
  - `POST /api/predict-bulk` — Batch CSV prediction
  - `GET /api/history`, `DELETE /api/history`, `DELETE /api/history/<id>`, `GET /api/history/export` — History management & CSV export
  - `GET /api/dashboard` — Saved patients and the scored held-out example patients
  - `GET /api/stats` — Summary statistics from `history.db`
  - `GET /api/model-info` — Selected model, test results, nested CV comparison, and permutation importance
  - `GET /api/sample-csv` — Download `sample_patients_bulk.csv`

### Streamlit App (`app.py`)

A 3-tab Streamlit dashboard configured via [`.streamlit/config.toml`](.streamlit/config.toml):

1. **Single Patient Assessment:** Clinical input form, predicted risk probability vs. tuned threshold (`20%`), risk level, and patient-specific SHAP breakdown that adds up exactly to the shown risk.
2. **Bulk Prediction (CSV):** Upload batch patient CSVs or test with `sample_patients_bulk.csv` and download scored results.
3. **Model & Feature Insights:** Displays the selected Random Forest's settings and test metrics, the nested cross-validation comparison of all 6 models, and permutation feature importance.

---

## Project Structure

```text
heart disease prediction/
├── heart.csv                       # Raw clinical dataset (918 records, 12 columns)
├── heart_disease.ipynb             # Exploratory notebook
├── data_preprocessing.py           # Leakage-free cleaning, KNN imputation, scaling & encoding
├── data_visualization.py           # Interactive Plotly Express EDA & dashboard generator
├── model_selection.py              # Nested CV: tunes & thresholds all 6 models, picks the winner
├── calibration_check.py           # Calibration check (Brier, ECE, reliability plot) & threshold re-choice
├── confidence_intervals.py         # 95% confidence intervals (Wilson + bootstrap) & threshold evidence
├── cholesterol_indicator_check.py  # Evidence for NOT adding a cholesterol-missing flag (shortcut learning)
├── cross_validation.py             # Stability check of the selected model (5-fold, 10-fold, 5x5)
├── save_model.py                   # Builds, verifies & reports the end-to-end joblib pipeline
├── explanations.py                 # Exact SHAP values per patient (shared by both apps)
├── shap_analysis.py                # Model-wide SHAP summary on the test patients
├── fairness_check.py               # Recall, specificity & calibration by sex and age group
├── flask_app.py                    # CardioScreen Flask backend & SQLite history API
├── app.py                          # Streamlit web application
├── Dockerfile                      # Container setup for Hugging Face Spaces / Docker hosts
├── .dockerignore                   # Excludes local caches, venv, and large artifacts
├── requirements.txt                # Full dependencies, pinned (Flask app + Streamlit, Plotly, matplotlib)
├── requirements-flask.txt          # Pinned dependencies for running the Flask app (used by Docker)
├── requirements-dev.txt            # requirements.txt + pytest
├── pytest.ini                      # Test configuration
├── tests/                          # 30 automated tests (preprocessing, model, SHAP, Flask API)
├── sample_patients_bulk.csv        # Sample CSV for bulk prediction testing
├── model_comparison_results.txt    # Written summary of the nested CV model comparison
├── random_forest_selection_rationale.txt  # Clinical & statistical rationale for the Random Forest
├── PROJECT_UPGRADE_NOTES.txt       # What changed in the upgrade, why, how to redeploy, what's next
├── templates/
│   └── index.html                  # CardioScreen frontend markup
├── static/
│   ├── style.css                   # CardioScreen styles
│   ├── script.js                   # Frontend interactivity, API calls & charts
│   └── images/heart.png            # Hero heart illustration
├── models/
│   ├── heart_disease_pipeline.joblib    # End-to-end production pipeline (raw -> prediction)
│   ├── selected_model.json              # Selected model, settings, threshold & test results
│   ├── nested_cv_summary.csv            # Nested CV comparison of all 6 models
│   ├── nested_cv_folds.csv              # Per-fold nested CV scores
│   ├── permutation_importance.csv       # Feature importance of the deployed model
│   ├── shap_importance.csv              # Mean |SHAP| per input (shown in both apps)
│   ├── shap_values_test.csv             # SHAP values for every test patient
│   ├── fairness_report.csv              # Fairness check by sex and age group
│   ├── confidence_intervals.csv         # 95% confidence intervals for the test results
│   ├── calibration_report.csv           # Calibration metrics per variant
│   └── cv_selected_*.csv                # Stability check reports
├── processed/
│   ├── train_processed.csv
│   ├── test_processed.csv
│   └── preprocessor.joblib
├── visualizations/                 # Generated Plotly HTML & PNG EDA charts
└── .streamlit/
    └── config.toml                 # Streamlit configuration
```

---

## Setup & Usage

### 1. Environment Setup

Create and activate a Python virtual environment, then install dependencies.

For the **full project** (Flask, Streamlit, and visualization scripts):

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Or for the **Flask app only**:

```bash
pip install -r requirements-flask.txt
```

For **development** (adds the test runner):

```bash
pip install -r requirements-dev.txt
```

> **Pinned versions:** every library is pinned to the exact version the saved `.joblib` pipeline was built and tested with (`scikit-learn==1.9.1`, `pandas==3.1.2`, `numpy==2.5.5`, …), and the Flask set was verified to resolve on Linux / Python 3.12 (the Docker and Render environment). A saved scikit-learn model must be loaded with the version that created it; if you upgrade, rebuild it with the pipeline scripts below and re-run the tests.

### Run the Tests

```bash
python -m pytest
```

30 automated tests in [`tests/`](tests/) (about 10 seconds) check the preprocessing (invalid zeros, one-hot encoding, unknown categories), the saved model (config and threshold agree, `predict` equals the `risk >= threshold` rule the apps use, sensible high/low-risk outputs), the SHAP explanations (contributions add up exactly, Shapley properties), and the Flask API (predictions, validation errors, bulk CSV, history, model info). Tests write to a temporary database via `HISTORY_DB`, never to your `history.db`.

### 2. Run the Web Apps

**Option A — Flask App (CardioScreen):**

```bash
# Local development:
python flask_app.py

# Production (Linux / cloud platforms):
gunicorn flask_app:app
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) locally (when the `PORT` environment variable is set, `flask_app.py` automatically binds to `0.0.0.0:$PORT`).

**Option B — Streamlit App:**

```bash
streamlit run app.py
```

**Option C — Docker / Hugging Face Spaces (Flask):**

```bash
docker build -t cardioscreen .
docker run -p 7860:7860 cardioscreen
```

Or deploy directly to a **Hugging Face Space** using the **Docker** SDK (the container runs on port `7860` as UID `1000`).

### 3. Re-run the ML Pipeline Scripts

Run any stage of the pipeline from the project root:

```bash
# 1. Preprocess dataset & save train/test splits + preprocessor
python data_preprocessing.py --output-dir processed

# 2. Generate interactive EDA visualizations
python data_visualization.py

# 3. Select the model with nested cross-validation (~5 minutes)
#    -> models/selected_model.json, models/nested_cv_*.csv
python model_selection.py

# 4. Calibration check: picks calibration + re-chooses threshold (~2 minutes)
#    -> models/calibration_report.csv, visualizations/calibration_curve.png
python calibration_check.py

# 5. Build, save, and verify the end-to-end joblib pipeline from selected_model.json
#    -> models/heart_disease_pipeline.joblib, models/permutation_importance.csv
python save_model.py

# 6. Confidence intervals for the test results + threshold evidence
#    -> models/confidence_intervals.csv, ranges added to models/selected_model.json
python confidence_intervals.py

# 7. Stability check of the selected model (5-fold, 10-fold, 5x5 repeated CV)
python cross_validation.py

# 8. Model-wide SHAP summary (~2 minutes)
#    -> models/shap_importance.csv, visualizations/shap_summary.png
python shap_analysis.py

# 9. Fairness check by sex and age (~4 minutes)
#    -> models/fairness_report.csv, visualizations/fairness_by_group.png
python fairness_check.py
```
