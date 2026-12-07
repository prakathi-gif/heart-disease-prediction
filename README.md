# Heart Disease Risk Prediction (CardioScreen)

An end-to-end machine learning project for clinical heart disease risk screening—covering leakage-free preprocessing, interactive exploratory data analysis, cost-sensitive model comparison, cross-validation, hyperparameter tuning, a serialized inference pipeline, and two interactive web interfaces (**Flask** and **Streamlit**).

**Live App (CardioScreen Flask):** [https://cardioscreen-ovp8.onrender.com/](https://cardioscreen-ovp8.onrender.com/) *(Hosted on Render Free tier — first load after inactivity may take ~30–60 seconds to wake up.)*

> **Medical Disclaimer:** This project is built for educational and decision-support purposes only. It is not a medical diagnosis and should not replace professional clinical evaluation.

---

## Table of Contents

- [Project Highlights](#project-highlights)
- [Dataset & Features](#dataset--features)
- [Machine Learning Pipeline](#machine-learning-pipeline)
  - [1. Preprocessing](#1-preprocessing)
  - [2. Exploratory Visualizations](#2-exploratory-visualizations)
  - [3. Model Comparison & Clinical Safety Selection](#3-model-comparison--clinical-safety-selection)
  - [4. Cross-Validation & Hyperparameter Tuning](#4-cross-validation--hyperparameter-tuning)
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

- **Clinical-Safety First:** Missing a true heart disease case (False Negative) carries far higher risk than flagging a healthy patient for follow-up (False Positive). Modeling therefore prioritizes **Recall**, **F2-score**, and probability threshold tuning over raw accuracy alone.
- **Leakage-Free Pipeline:** Train/test splitting happens before imputation and scaling; zero-value cleaning, KNN imputation, scaling, ordinal encoding, probability calibration, and threshold classification are bundled into a single `joblib` pipeline (`models/heart_disease_pipeline.joblib`).
- **Two Web Interfaces:**
  - **CardioScreen (Flask + Vanilla JS/HTML/CSS):** Single-patient risk assessment with live BPM heart animation, baseline-perturbation factor explanations, bulk CSV upload (up to 5,000 rows), SQLite prediction history & CSV export, summary dashboard, and model diagnostics.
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
- **Numeric Pipeline:** `StandardScaler` followed by `KNNImputer(n_neighbors=5)` fit strictly on the training split.
- **Binary & Categorical Encoding:** `SimpleImputer(strategy="most_frequent")` for `FastingBS`; `OrdinalEncoder` with explicit clinical category mappings (`Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`).
- **Saved Artifacts:** `processed/train_processed.csv`, `processed/test_processed.csv`, and `processed/preprocessor.joblib`.

### 2. Exploratory Visualizations

Implemented in [`data_visualization.py`](data_visualization.py) (with initial exploration in [`heart_disease.ipynb`](heart_disease.ipynb)):

- Generates interactive Plotly HTML charts (and static PNG plots) inside `visualizations/`, covering target balance, numeric histograms, categorical vs. target comparisons, outlier boxplots, correlation heatmap, `Age` vs. `MaxHR` scatter, target correlation bar chart, clinical trends by age, sunburst breakdown, violin plots, and a combined `dashboard.html`.

### 3. Model Comparison & Clinical Safety Selection

Implemented in [`model_training.py`](model_training.py) and documented in [`model_comparison_results.txt`](model_comparison_results.txt) and [`svm_selection_rationale.txt`](svm_selection_rationale.txt):

- **Stage 1 (Baseline, unweighted, threshold = 0.50):** Evaluated Logistic Regression, Support Vector Machine (RBF), Decision Tree, Random Forest, and KNN Classifier. Even top baseline models missed 10–11 out of 102 positive test patients.
- **Stage 2 (Cost-Sensitive + CV Threshold Tuning):** Applied `class_weight={0: 1, 1: 2}` and 5-fold stratified out-of-fold probability threshold tuning targeting **Recall >= 0.95** while maximizing **F2-score**.

| Model | Tuned Threshold | Test Accuracy | Test Precision | Test Recall | Test F1 | Test F2 | Test ROC-AUC | Test FN | Test FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine (RBF)** | **0.18** | **0.8315** | **0.7710** | **0.9902** | **0.8670** | **0.9369** | **0.9187** | **1** | **30** |
| KNN Classifier | 0.20 | 0.7989 | 0.7338 | 1.0000 | 0.8465 | 0.9324 | 0.9302 | 0 | 37 |
| Logistic Regression | 0.43 | 0.8478 | 0.8083 | 0.9510 | 0.8739 | 0.9186 | 0.9042 | 5 | 23 |
| Random Forest | 0.32 | 0.8043 | 0.7500 | 0.9706 | 0.8462 | 0.9167 | 0.9289 | 3 | 33 |
| Decision Tree | 0.90 | 0.7880 | 0.8387 | 0.7647 | 0.8000 | 0.7784 | 0.7909 | 24 | 15 |

**Selected Model:** RBF Support Vector Machine — achieved the highest F2-score (`0.9369`), caught **101 of 102** diseased test patients (`1` False Negative), maintained `98%` precision on negative predictions, and achieved the highest unweighted 5-fold CV accuracy (`0.8556`) and F1 (`0.8734`).

### 4. Cross-Validation & Hyperparameter Tuning

- **Cross-Validation ([`cross_validation.py`](cross_validation.py)):** Evaluates fold-by-fold stability across 5-fold, 10-fold, and 5x5 repeated stratified CV (`models/cv_*.csv`). Across 5x5 repeated stratified CV (25 splits), the tuned SVM pipeline achieved mean Recall `0.9776`, mean F2 `0.9124`, and mean ROC-AUC `0.9090`.
- **Hyperparameter Tuning ([`hyperparameter_tuning.py`](hyperparameter_tuning.py)):** Runs 5-fold stratified `GridSearchCV` over RBF and linear SVC kernels, `C`, `gamma`, and `class_weight`. Selected configuration:
  - `SVC(kernel="rbf", C=1.0, gamma=0.1, class_weight={0: 1, 1: 1})`
  - Probability calibration via `CalibratedClassifierCV(..., cv=3, ensemble=False)`
  - Decision rule via `FixedThresholdClassifier(threshold=0.15)`
  - Held-out test performance: **99.02% Recall** (`1` FN, `32` FP), **0.9274 ROC-AUC**, **0.9335 F2-score**, and **0.9162** 25-fold CV ROC-AUC (`models/svm_tuning_comparison.csv`).
- **Deployment Pipeline ([`save_model.py`](save_model.py)):** Combines `replace_invalid_zeros`, `build_preprocessor()`, calibrated `SVC`, and `FixedThresholdClassifier(threshold=0.15)` into [`models/heart_disease_pipeline.joblib`](models/heart_disease_pipeline.joblib) so raw patient inputs (including `0` for unknown `RestingBP` or `Cholesterol`) can be scored directly.

---

## Web Applications

### Flask App (`flask_app.py` — CardioScreen)

A full-stack Flask application serving [`templates/index.html`](templates/index.html) with [`static/style.css`](static/style.css) and [`static/script.js`](static/script.js).

- **Tabs & Features:**
  - **Assessment:** Interactive form with preset patient profiles (`Low-risk`, `Mixed`, `High-risk`), synchronized sliders, live heart-rate BPM animation, risk band (`Low risk`, `Elevated risk`, `High risk`), patient-specific feature contribution analysis (comparing each input against a healthy baseline), and tailored guidance.
  - **Bulk:** Upload a CSV (up to 5,000 rows; sample template provided via [`sample_patients_bulk.csv`](sample_patients_bulk.csv)) for batch risk scoring.
  - **Dashboard:** Live aggregate metrics and risk breakdown across saved predictions.
  - **History:** SQLite-backed (`history.db`, auto-created at runtime) prediction log with individual deletion, clear-all, and CSV export.
  - **Model:** Displays tuning comparison, 5-model benchmark, and SVM permutation feature importance.
  - **Learn:** Clinical explanation of the input features.
- **API Endpoints:**
  - `GET /` — Web interface
  - `GET /api/health` — Service status & active classification threshold
  - `POST /api/predict` — Single-patient JSON prediction, explanation, and optional history persistence
  - `POST /api/predict-bulk` — Batch CSV prediction
  - `GET /api/history`, `DELETE /api/history`, `DELETE /api/history/<id>`, `GET /api/history/export` — History management & CSV export
  - `GET /api/stats` — Summary statistics from `history.db`
  - `GET /api/model-info` — Model comparison, tuning, and permutation importance metrics
  - `GET /api/sample-csv` — Download `sample_patients_bulk.csv`

### Streamlit App (`app.py`)

A 3-tab Streamlit dashboard configured via [`.streamlit/config.toml`](.streamlit/config.toml):

1. **Single Patient Assessment:** Clinical input form, predicted risk probability vs. tuned threshold (`15%`), risk level, and patient-specific factor impact breakdown.
2. **Bulk Prediction (CSV):** Upload batch patient CSVs or test with `sample_patients_bulk.csv` and download scored results.
3. **Model & Feature Insights:** Displays selected SVM test metrics, all-model comparison table, tuning comparison, and permutation feature importance.

---

## Project Structure

```text
heart disease prediction/
├── heart.csv                       # Raw clinical dataset (918 records, 12 columns)
├── heart_disease.ipynb             # Exploratory notebook
├── data_preprocessing.py           # Leakage-free cleaning, KNN imputation, scaling & encoding
├── data_visualization.py           # Interactive Plotly Express EDA & dashboard generator
├── model_training.py               # 5-model cost-sensitive training & CV threshold tuning
├── cross_validation.py             # 5-fold, 10-fold & 5x5 repeated stratified CV evaluation
├── hyperparameter_tuning.py        # GridSearchCV for SVC + calibration & threshold tuning
├── save_model.py                   # Builds & verifies end-to-end joblib pipeline
├── flask_app.py                    # CardioScreen Flask backend & SQLite history API
├── app.py                          # Streamlit web application
├── Dockerfile                      # Container setup for Hugging Face Spaces / Docker hosts
├── .dockerignore                   # Excludes local caches, venv, and large artifacts
├── requirements.txt                # Full dependencies (Flask, Gunicorn, Streamlit, Plotly, ML)
├── requirements-flask.txt          # Minimal dependencies for running the Flask app
├── sample_patients_bulk.csv        # Sample CSV for bulk prediction testing
├── model_comparison_results.txt    # Written summary of Stage 1 & Stage 2 model benchmarks
├── svm_selection_rationale.txt     # Clinical & statistical rationale for selecting RBF SVM
├── templates/
│   └── index.html                  # CardioScreen frontend markup
├── static/
│   ├── style.css                   # CardioScreen styles
│   ├── script.js                   # Frontend interactivity, API calls & charts
│   └── images/heart.png            # Hero heart illustration
├── models/
│   ├── heart_disease_pipeline.joblib    # End-to-end production pipeline (raw -> prediction)
│   ├── best_tuned_svm_pipeline.joblib   # Tuned SVM pipeline on preprocessed features
│   ├── best_model.joblib                # Stage 2 selected SVM classifier
│   ├── model_comparison.csv             # 5-model tuned metrics
│   ├── svm_tuning_comparison.csv        # Baseline vs. GridSearch-tuned SVM metrics
│   ├── svm_gridsearch_results.csv       # Full GridSearchCV results
│   ├── svm_permutation_importance.csv   # Feature permutation importance
│   └── cv_*.csv                         # Cross-validation reports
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

> **Note on `scikit-learn` version:** [`requirements.txt`](requirements.txt) and [`requirements-flask.txt`](requirements-flask.txt) pin `scikit-learn==1.9.1` to match the serialized `.joblib` pipeline. If you run a different `scikit-learn` version, regenerate the saved pipeline first with `python save_model.py`.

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

# 3. Train & compare all 5 models with cost-sensitive threshold tuning
python model_training.py

# 4. Run 5-fold, 10-fold, and 5x5 repeated cross-validation
python cross_validation.py

# 5. Run GridSearchCV hyperparameter tuning for SVM
python hyperparameter_tuning.py

# 6. Build, save, and verify the end-to-end joblib pipeline
python save_model.py
```
