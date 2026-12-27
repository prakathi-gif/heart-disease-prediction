"""Flask backend for the Heart Disease Risk Prediction project.

Run:   python flask_app.py
Open:  http://127.0.0.1:5000
"""

import json
import os
import sqlite3
import sys
import tempfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_file
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))  # lets joblib find data_preprocessing.py

MODEL_PATH = BASE_DIR / "models" / "heart_disease_pipeline.joblib"
# HISTORY_DB lets tests (or a host with a persistent disk) choose where history is stored.
DB_PATH = Path(os.environ.get("HISTORY_DB", BASE_DIR / "history.db"))
SAMPLE_CSV = BASE_DIR / "sample_patients_bulk.csv"
DATASET_CSV = BASE_DIR / "heart.csv"
MAX_BULK_ROWS = 5000

from explanations import FEATURES, HEALTHY_REFERENCE, shapley_values  # noqa: E402

# name: (minimum, maximum, type)
NUMBER_FIELDS = {
    "Age": (20, 100, int),
    "RestingBP": (0, 250, int),
    "Cholesterol": (0, 700, int),
    "MaxHR": (50, 220, int),
    "Oldpeak": (-3.0, 7.0, float),
}

CHOICE_FIELDS = {
    "Sex": ["M", "F"],
    "ChestPainType": ["ATA", "NAP", "ASY", "TA"],
    "FastingBS": [0, 1],
    "RestingECG": ["Normal", "ST", "LVH"],
    "ExerciseAngina": ["N", "Y"],
    "ST_Slope": ["Up", "Flat", "Down"],
}


FEATURE_INFO = {
    "ST_Slope": ("ST slope", "Slope of the ST segment at peak exercise. The strongest predictor in this dataset."),
    "ExerciseAngina": ("Exercise angina", "Chest pain triggered by exercise."),
    "ChestPainType": ("Chest pain type", "Asymptomatic (ASY) is strongly linked to positive cases."),
    "MaxHR": ("Max heart rate", "A lower peak heart rate is linked to higher risk."),
    "Oldpeak": ("ST depression (Oldpeak)", "ST depression caused by exercise, compared with rest."),
    "Sex": ("Sex", "Males show a higher rate of heart disease in this dataset."),
    "FastingBS": ("Fasting blood sugar", "Fasting blood sugar above 120 mg/dL."),
    "Age": ("Age", "Risk rises noticeably after about 50."),
    "RestingBP": ("Resting blood pressure", "Resting blood pressure in mm Hg."),
    "Cholesterol": ("Cholesterol", "Serum cholesterol in mg/dL."),
    "RestingECG": ("Resting ECG", "Resting electrocardiogram result."),
}

VALUE_LABELS = {
    "Sex": {"M": "Male", "F": "Female"},
    "ChestPainType": {"ATA": "Atypical angina", "NAP": "Non-anginal pain",
                      "ASY": "Asymptomatic", "TA": "Typical angina"},
    "ExerciseAngina": {"N": "No", "Y": "Yes"},
    "FastingBS": {0: "120 mg/dL or lower", 1: "Above 120 mg/dL"},
}

ADVICE = {
    "RestingBP": "Keep blood pressure in check: less salt, regular activity and regular BP checks.",
    "Cholesterol": "Eat less fried and processed food, add more fibre, and ask your doctor about a lipid profile.",
    "FastingBS": "Get your blood sugar checked and cut down on sugary food and drinks.",
    "MaxHR": "Build fitness slowly with brisk walking or cycling, as your doctor allows.",
    "ExerciseAngina": "Chest pain during effort needs a doctor's review. Stop and rest if it happens.",
    "ChestPainType": "Tell your doctor about any chest pain, even if it feels mild.",
    "Oldpeak": "A stress-test ECG result like this is worth reviewing with a cardiologist.",
    "ST_Slope": "Ask a cardiologist to review your stress-test ECG.",
    "RestingECG": "Ask your doctor to review your resting ECG.",
    "Age": "Regular heart check-ups matter more as you get older.",
}

if not MODEL_PATH.is_file():
    sys.exit(f"Model file not found: {MODEL_PATH}\nRun  python save_model.py  first.")

pipeline = joblib.load(MODEL_PATH)
THRESHOLD = float(getattr(pipeline.named_steps["classifier"], "threshold", 0.15))

app = Flask(__name__)


# ---------- database (prediction history) ----------

def run_query(sql, params=(), fetch=False):
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        cursor = con.execute(sql, params)
        rows = cursor.fetchall() if fetch else None
        con.commit()
        return rows
    finally:
        con.close()


def init_db():
    global DB_PATH
    create_sql = """CREATE TABLE IF NOT EXISTS predictions (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               created_at TEXT NOT NULL,
               patient_name TEXT,
               age INTEGER, sex TEXT, chest_pain TEXT, resting_bp INTEGER,
               cholesterol INTEGER, fasting_bs INTEGER, resting_ecg TEXT,
               max_hr INTEGER, exercise_angina TEXT, oldpeak REAL, st_slope TEXT,
               probability REAL NOT NULL,
               prediction INTEGER NOT NULL
           )"""
    try:
        run_query(create_sql)
    except (sqlite3.OperationalError, OSError):
        DB_PATH = Path(tempfile.gettempdir()) / "history.db"
        run_query(create_sql)

    columns = [r["name"] for r in run_query("PRAGMA table_info(predictions)", fetch=True)]
    if "patient_name" not in columns:  # older history.db files
        run_query("ALTER TABLE predictions ADD COLUMN patient_name TEXT")


def save_to_history(patient, probability, prediction, name=""):
    run_query(
        """INSERT INTO predictions
           (created_at, patient_name, age, sex, chest_pain, resting_bp, cholesterol, fasting_bs,
            resting_ecg, max_hr, exercise_angina, oldpeak, st_slope, probability, prediction)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            name,
            patient["Age"], patient["Sex"], patient["ChestPainType"], patient["RestingBP"],
            patient["Cholesterol"], patient["FastingBS"], patient["RestingECG"],
            patient["MaxHR"], patient["ExerciseAngina"], patient["Oldpeak"],
            patient["ST_Slope"], probability, prediction,
        ),
    )


# ---------- helpers ----------

def error(message, details=None, status=400):
    return jsonify({"error": message, "details": details or []}), status


def validate_patient(data):
    """Check one patient's values. Returns (clean_patient, list_of_problems)."""
    clean, problems = {}, []

    for name, (low, high, kind) in NUMBER_FIELDS.items():
        try:
            value = float(data.get(name))
        except (TypeError, ValueError):
            problems.append(f"{name} must be a number.")
            continue
        if not low <= value <= high:
            problems.append(f"{name} must be between {low} and {high}.")
            continue
        clean[name] = int(value) if kind is int else value

    for name, options in CHOICE_FIELDS.items():
        value = data.get(name)
        if name == "FastingBS":
            try:
                value = int(value)
            except (TypeError, ValueError):
                value = None
        if value not in options:
            problems.append(f"{name} must be one of: {', '.join(str(o) for o in options)}.")
        else:
            clean[name] = value

    return clean, problems


def explain(patient):
    """Exact Shapley values (SHAP): each input's share of the risk above a healthy reference.

    reference risk + all impacts = this patient's risk (exactly), and effects
    of inputs acting together are shared fairly between them.
    """
    contributions, reference_risk, _ = shapley_values(pipeline, patient, HEALTHY_REFERENCE)

    factors = []
    for feature, contribution in contributions.items():
        impact = round(contribution * 100, 1)
        if impact >= 0.5:
            effect = "increases"
        elif impact <= -0.5:
            effect = "lowers"
        else:
            effect = "neutral"
        value = patient[feature]
        title, why = FEATURE_INFO[feature]
        factors.append({
            "feature": feature,
            "title": title,
            "value": VALUE_LABELS.get(feature, {}).get(value, value),
            "impact": impact,
            "effect": effect,
            "why": why,
        })
    return sorted(factors, key=lambda f: abs(f["impact"]), reverse=True), reference_risk


def model_config():
    """Settings and test results of the deployed model (models/selected_model.json)."""
    path = BASE_DIR / "models" / "selected_model.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def risk_band(probability):
    if probability < THRESHOLD:
        return "Low risk"
    return "Elevated risk" if probability < 0.5 else "High risk"


def build_advice(factors):
    tips = []
    for f in factors:
        if f["effect"] == "increases" and f["feature"] in ADVICE:
            tips.append({"title": f["title"], "tip": ADVICE[f["feature"]]})
    return tips[:4]


# ---------- pages and API ----------

@app.get("/")
def home():
    return render_template("index.html", threshold=round(THRESHOLD * 100),
                           test=model_config().get("test_set", {}))


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "threshold": THRESHOLD})


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error("Send the patient details as JSON.")

    patient, problems = validate_patient(data)
    if problems:
        return error("Please fix these values.", problems)

    patient_df = pd.DataFrame([patient], columns=FEATURES)
    probability = float(pipeline.predict_proba(patient_df)[0, 1])
    # Same rule as FixedThresholdClassifier (risk >= threshold), without running the model twice.
    prediction = int(probability >= THRESHOLD)

    # The what-if simulator sends save=false so experiments are not stored.
    if data.get("save", True) is not False:
        name = str(data.get("PatientName") or "").strip()[:60]
        save_to_history(patient, probability, prediction, name)

    # The what-if simulator only needs the risk, so it can skip the explanation.
    if data.get("explain", True) is not False:
        factors, reference_risk = explain(patient)
    else:
        factors, reference_risk = [], None
    return jsonify({
        "prediction": prediction,
        "band": risk_band(probability),
        "probability_percent": round(probability * 100, 1),
        "threshold_percent": round(THRESHOLD * 100),
        "factors": factors,
        "reference_percent": None if reference_risk is None else round(reference_risk * 100, 1),
        "explanation_method": "exact Shapley values (SHAP) vs a healthy reference patient",
        "advice": build_advice(factors),
        "imputed": [f for f in ("RestingBP", "Cholesterol") if patient[f] == 0],
    })


@app.post("/api/predict-bulk")
def predict_bulk():
    upload = request.files.get("file")
    if upload is None or upload.filename == "":
        return error("Choose a CSV file first.")

    try:
        df = pd.read_csv(upload, encoding="utf-8-sig")
    except Exception:
        return error("That file could not be read. Upload a valid CSV file.")

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return error("The CSV is missing required columns.", [", ".join(missing)])
    if df.empty:
        return error("The CSV has no patient rows.")
    if len(df) > MAX_BULK_ROWS:
        return error(f"Upload at most {MAX_BULK_ROWS} patients at a time.")

    patients, problems = [], []
    for number, record in enumerate(df[FEATURES].to_dict("records"), start=1):
        clean, row_problems = validate_patient(record)
        if row_problems:
            problems.extend(f"Row {number}: {p}" for p in row_problems)
        else:
            patients.append(clean)
    if problems:
        return error("Some rows have invalid values.", problems[:8])

    result = pd.DataFrame(patients, columns=FEATURES)
    probabilities = pipeline.predict_proba(result)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)  # same rule as pipeline.predict
    result["RiskPercent"] = (probabilities * 100).round(1)
    result["Prediction"] = predictions
    result["Status"] = ["At risk" if p == 1 else "Low risk" for p in predictions]

    at_risk = int((predictions == 1).sum())
    return jsonify({
        "total": len(result),
        "at_risk": at_risk,
        "low_risk": len(result) - at_risk,
        "rows": result.to_dict("records"),
    })


@app.get("/api/history")
def history():
    rows = run_query("SELECT * FROM predictions ORDER BY id DESC LIMIT 100", fetch=True)
    return jsonify([dict(r) for r in rows])


@app.delete("/api/history")
def clear_history():
    run_query("DELETE FROM predictions")
    return jsonify({"status": "cleared"})


@app.delete("/api/history/<int:record_id>")
def delete_record(record_id):
    run_query("DELETE FROM predictions WHERE id = ?", (record_id,))
    return jsonify({"status": "deleted"})


@app.get("/api/history/export")
def export_history():
    rows = run_query("SELECT * FROM predictions ORDER BY id DESC", fetch=True)
    csv_text = pd.DataFrame([dict(r) for r in rows]).to_csv(index=False)
    return Response(csv_text, mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=prediction_history.csv"})


@app.get("/api/stats")
def stats():
    rows = [dict(r) for r in run_query("SELECT * FROM predictions ORDER BY id", fetch=True)]
    total = len(rows)
    at_risk = sum(r["prediction"] for r in rows)
    probs = [r["probability"] * 100 for r in rows]
    return jsonify({
        "total": total,
        "at_risk": at_risk,
        "low_risk": total - at_risk,
        "average_risk": round(sum(probs) / total, 1) if total else 0,
        "threshold_percent": round(THRESHOLD * 100),
        "buckets": {
            "low": sum(1 for p in probs if p < THRESHOLD * 100),
            "elevated": sum(1 for p in probs if THRESHOLD * 100 <= p < 50),
            "high": sum(1 for p in probs if p >= 50),
        },
        "by_sex": {sex: sum(1 for r in rows if r["sex"] == sex) for sex in ("M", "F")},
        "recent": [round(p, 1) for p in probs[-12:]],
    })


# Dataset column -> history column, so saved and example patients share one shape.
HISTORY_COLUMNS = {
    "Age": "age", "Sex": "sex", "ChestPainType": "chest_pain", "RestingBP": "resting_bp",
    "Cholesterol": "cholesterol", "FastingBS": "fasting_bs", "RestingECG": "resting_ecg",
    "MaxHR": "max_hr", "ExerciseAngina": "exercise_angina", "Oldpeak": "oldpeak",
    "ST_Slope": "st_slope",
}


@lru_cache(maxsize=1)
def example_patients():
    """The 184 held-out test patients, scored by the model, for the dashboard's example view."""
    if not DATASET_CSV.is_file():
        return []
    df = pd.read_csv(DATASET_CSV).drop_duplicates()
    # Same split as preprocess_data(), so none of these patients were used in training.
    _, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["HeartDisease"])
    probabilities = pipeline.predict_proba(test[FEATURES])[:, 1]
    rows = test[FEATURES].rename(columns=HISTORY_COLUMNS)
    rows["actual"] = test["HeartDisease"]
    rows["probability"] = probabilities
    rows["prediction"] = (probabilities >= THRESHOLD).astype(int)
    rows["id"] = range(1, len(rows) + 1)
    return rows.to_dict("records")


@app.get("/api/dashboard")
def dashboard():
    saved = run_query("SELECT * FROM predictions ORDER BY id", fetch=True)
    return jsonify({
        "threshold_percent": round(THRESHOLD * 100),
        "saved": [dict(r) for r in saved],
        "example": example_patients(),
    })


@app.get("/api/model-info")
def model_info():
    def read(name):
        path = BASE_DIR / "models" / name
        return pd.read_csv(path).to_dict("records") if path.is_file() else []

    config = model_config()
    return jsonify({
        "threshold_percent": round(THRESHOLD * 100),
        "model": config.get("model", ""),
        "params": config.get("params", {}),
        "calibration": config.get("calibration"),
        "target_recall": config.get("target_recall"),
        "test": config.get("test_set", {}),
        "test_ci": config.get("test_set_ci", {}),
        "models": read("nested_cv_summary.csv"),
        "importance": read("permutation_importance.csv"),
        "shap": read("shap_importance.csv"),
        "fairness": read("fairness_report.csv"),
    })


@app.get("/api/sample-csv")
def sample_csv():
    if not SAMPLE_CSV.is_file():
        return error("Sample file not found.", status=404)
    return send_file(SAMPLE_CSV, mimetype="text/csv", as_attachment=True,
                     download_name="sample_patients_bulk.csv")


init_db()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    app.run(host=host, port=port, debug=False)
