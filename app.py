"""Streamlit web application for Heart Disease risk prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import pandas as pd
import streamlit as st

from explanations import HEALTHY_REFERENCE, shapley_values

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

MODEL_PATH = Path("models/heart_disease_pipeline.joblib")
SELECTED_MODEL_PATH = Path("models/selected_model.json")
NESTED_CV_SUMMARY_PATH = Path("models/nested_cv_summary.csv")
IMPORTANCE_PATH = Path("models/permutation_importance.csv")
SHAP_IMPORTANCE_PATH = Path("models/shap_importance.csv")
FAIRNESS_PATH = Path("models/fairness_report.csv")
SAMPLE_CSV_PATH = Path("sample_patients_bulk.csv")
DEFAULT_THRESHOLD = 0.5  # only used if the saved pipeline has no threshold
REQUIRED_COLUMNS = [
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
    "Oldpeak",
    "ST_Slope",
]

CHEST_PAIN_LABELS = {
    "ATA": "ATA (Atypical angina)",
    "NAP": "NAP (Non-anginal pain)",
    "ASY": "ASY (Asymptomatic)",
    "TA": "TA (Typical angina)",
}
SEX_LABELS = {"M": "Male (M)", "F": "Female (F)"}
ANGINA_LABELS = {"N": "No (N)", "Y": "Yes (Y)"}
FASTING_BS_LABELS = {0: "No (<= 120 mg/dL)", 1: "Yes (> 120 mg/dL)"}


FEATURE_DESCRIPTIONS = {
    "ST_Slope": "Slope of peak-exercise ST segment (strongest dataset predictor, r = 0.60)",
    "ExerciseAngina": "Chest pain triggered by exercise (r = 0.49)",
    "ChestPainType": "Type of chest pain; ASY is strongly linked to positive cases (r = 0.46)",
    "MaxHR": "Maximum heart rate achieved; lower peak HR increases risk (r = -0.41)",
    "Oldpeak": "ST depression induced by exercise relative to rest (r = 0.38)",
    "Sex": "Biological sex; males show higher positive prevalence in this dataset",
    "FastingBS": "Fasting blood sugar > 120 mg/dL (r = 0.26)",
    "Age": "Patient age in years; risk rises notably after age 50 (r = 0.24)",
    "RestingBP": "Resting blood pressure in mm Hg (0 is KNN-imputed)",
    "Cholesterol": "Serum cholesterol in mg/dL (0 is KNN-imputed)",
    "RestingECG": "Resting electrocardiogram result",
}


@st.cache_resource(max_entries=1)
def load_pipeline(model_path: str = str(MODEL_PATH)) -> Pipeline:
    """Load the saved preprocessing and tuned model pipeline once."""
    return joblib.load(model_path)


def _format_input_value(feature: str, value: int | float | str) -> str:
    """Format raw feature values into readable labels for explanation tables."""
    if feature == "ChestPainType":
        return CHEST_PAIN_LABELS.get(str(value), str(value))
    if feature == "Sex":
        return SEX_LABELS.get(str(value), str(value))
    if feature == "ExerciseAngina":
        return ANGINA_LABELS.get(str(value), str(value))
    if feature == "FastingBS":
        return FASTING_BS_LABELS.get(int(value), str(value))
    if feature in {"RestingBP", "Cholesterol"} and float(value) == 0.0:
        return "0 (missing -> KNN-imputed)"
    return str(value)


def explain_patient_prediction(
    pipeline: Pipeline,
    patient_df: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """Exact Shapley values (SHAP) of each input vs a healthy reference patient.

    Returns (table, reference_risk); reference_risk + sum of impacts equals the
    patient's predicted risk exactly.
    """
    patient = patient_df.iloc[0].to_dict()
    contributions, reference_risk, _ = shapley_values(pipeline, patient, HEALTHY_REFERENCE)
    rows: list[dict[str, object]] = []
    for feature, baseline_val in HEALTHY_REFERENCE.items():
        impact_pct = contributions[feature] * 100.0

        if impact_pct >= 0.5:
            direction = "Increases risk"
        elif impact_pct <= -0.5:
            direction = "Lowers risk (protective)"
        else:
            direction = "Neutral / minimal effect"

        rows.append(
            {
                "Feature": feature,
                "Entered value": _format_input_value(
                    feature, patient_df.iloc[0][feature]
                ),
                "Healthy reference": _format_input_value(feature, baseline_val),
                "Risk impact (% pts)": round(impact_pct, 1),
                "Effect": direction,
                "Why it matters": FEATURE_DESCRIPTIONS[feature],
            }
        )

    table = (
        pd.DataFrame(rows)
        .sort_values(by="Risk impact (% pts)", ascending=False, key=lambda s: s.abs())
        .reset_index(drop=True)
    )
    return table, reference_risk


def run_bulk_predictions(
    pipeline: Pipeline, patients_df: pd.DataFrame
) -> pd.DataFrame:
    """Run batch predictions on an uploaded DataFrame and append result columns."""
    features_df = patients_df[REQUIRED_COLUMNS].copy()
    probs = pipeline.predict_proba(features_df)[:, 1]
    threshold = float(getattr(pipeline.named_steps["classifier"], "threshold", DEFAULT_THRESHOLD))
    preds = (probs >= threshold).astype(int)  # same rule as pipeline.predict, one model run

    result_df = patients_df.copy()
    result_df["HeartDisease_Risk (%)"] = (probs * 100.0).round(1)
    result_df["Predicted_HeartDisease"] = preds.astype(int)
    result_df["Risk_Status"] = result_df["Predicted_HeartDisease"].map(
        {0: "Low risk (No disease)", 1: "At risk (Heart disease)"}
    )
    return result_df


@st.cache_data(ttl="1h")
def load_csv_if_exists(path_str: str) -> pd.DataFrame | None:
    """Load a CSV report file if it exists on disk."""
    path = Path(path_str)
    if not path.is_file():
        return None
    return pd.read_csv(path)


@st.cache_data(ttl="1h")
def load_json_if_exists(path_str: str) -> dict | None:
    """Load a JSON report file (e.g. selected_model.json) if it exists on disk."""
    path = Path(path_str)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


st.set_page_config(
    page_title="Heart disease risk prediction",
    page_icon=":material/cardiology:",
    layout="centered",
)

st.title("Heart disease risk prediction", anchor=False)
st.caption(
    "Clinical risk screening powered by a KNN-imputation and calibrated Random Forest pipeline."
)

if not MODEL_PATH.is_file():
    st.error(
        f"Saved pipeline not found at `{MODEL_PATH}`. Run `python save_model.py` first to generate it.",
        title="Model file missing",
        icon=":material/error:",
    )
    st.stop()

predict_tab, bulk_tab, model_info_tab = st.tabs(
    ["Predict", "Bulk predict", "Model info"],
    on_change="rerun",
)

if predict_tab.open:
    with predict_tab:
        with st.form("patient_input_form", border=True):
            st.subheader("Patient health attributes")
            left_col, right_col = st.columns(2, gap="medium")

            with left_col:
                age = st.number_input(
                    "Age (years)",
                    min_value=20,
                    max_value=100,
                    value=54,
                    step=1,
                    key="age",
                )
                sex = st.selectbox(
                    "Sex",
                    options=["M", "F"],
                    index=0,
                    format_func=lambda v: SEX_LABELS[v],
                    key="sex",
                )
                resting_bp = st.number_input(
                    "Resting blood pressure (mm Hg)",
                    min_value=0,
                    max_value=250,
                    value=130,
                    step=1,
                    help="Type 0 if unknown; KNNImputer estimates missing values.",
                    key="resting_bp",
                )
                cholesterol = st.number_input(
                    "Cholesterol (mg/dL)",
                    min_value=0,
                    max_value=700,
                    value=220,
                    step=1,
                    help="Type 0 if unknown; KNNImputer estimates missing values.",
                    key="cholesterol",
                )
                fasting_bs = st.selectbox(
                    "Fasting blood sugar > 120 mg/dL",
                    options=[0, 1],
                    index=0,
                    format_func=lambda v: FASTING_BS_LABELS[v],
                    key="fasting_bs",
                )
                max_hr = st.number_input(
                    "Maximum heart rate achieved (bpm)",
                    min_value=50,
                    max_value=220,
                    value=140,
                    step=1,
                    key="max_hr",
                )

            with right_col:
                chest_pain = st.selectbox(
                    "Chest pain type",
                    options=["ATA", "NAP", "ASY", "TA"],
                    index=0,
                    format_func=lambda v: CHEST_PAIN_LABELS[v],
                    key="chest_pain",
                )
                resting_ecg = st.selectbox(
                    "Resting ECG",
                    options=["Normal", "ST", "LVH"],
                    index=0,
                    key="resting_ecg",
                )
                exercise_angina = st.selectbox(
                    "Exercise-induced angina",
                    options=["N", "Y"],
                    index=0,
                    format_func=lambda v: ANGINA_LABELS[v],
                    key="exercise_angina",
                )
                st_slope = st.selectbox(
                    "ST slope",
                    options=["Up", "Flat", "Down"],
                    index=0,
                    key="st_slope",
                )
                oldpeak = st.number_input(
                    "Oldpeak (ST depression)",
                    min_value=-3.0,
                    max_value=7.0,
                    value=0.6,
                    step=0.1,
                    format="%.1f",
                    help="Exercise-induced ST depression relative to rest.",
                    key="oldpeak",
                )

            submitted = st.form_submit_button(
                "Predict heart disease risk",
                type="primary",
                icon=":material/health_and_safety:",
                width="stretch",
            )

        if submitted:
            patient_df = pd.DataFrame(
                [
                    {
                        "Age": int(age),
                        "Sex": sex,
                        "ChestPainType": chest_pain,
                        "RestingBP": int(resting_bp),
                        "Cholesterol": int(cholesterol),
                        "FastingBS": int(fasting_bs),
                        "RestingECG": resting_ecg,
                        "MaxHR": int(max_hr),
                        "ExerciseAngina": exercise_angina,
                        "Oldpeak": float(oldpeak),
                        "ST_Slope": st_slope,
                    }
                ]
            )

            with st.skeleton(height=360):
                pipeline = load_pipeline()
                threshold = float(
                    getattr(
                        pipeline.named_steps["classifier"],
                        "threshold",
                        DEFAULT_THRESHOLD,
                    )
                )
                probability = float(pipeline.predict_proba(patient_df)[0, 1])
                prediction = int(probability >= threshold)  # same rule as pipeline.predict
                reasons_df, reference_risk = explain_patient_prediction(
                    pipeline, patient_df
                )

                with st.container(border=True):
                    st.subheader("Prediction result")
                    if prediction == 1:
                        st.error(
                            "This patient profile is flagged as **at risk of heart disease** "
                            f"(estimated risk **{probability * 100:.1f}%** >= **{threshold * 100:.0f}%** safety threshold). "
                            "Clinical follow-up and further diagnostic testing are recommended.",
                            title="Heart disease risk detected",
                            icon=":material/warning:",
                        )
                    else:
                        st.success(
                            "This patient profile is classified as **low risk / no heart disease** "
                            f"(estimated risk **{probability * 100:.1f}%** < **{threshold * 100:.0f}%** safety threshold).",
                            title="Low heart disease risk predicted",
                            icon=":material/check_circle:",
                        )

                    metric_left, metric_right = st.columns(2)
                    metric_left.metric(
                        "Predicted risk probability",
                        f"{probability * 100:.1f}%",
                        border=True,
                        height="stretch",
                    )
                    metric_right.metric(
                        "Safety decision threshold",
                        f"{threshold * 100:.0f}%",
                        border=True,
                        height="stretch",
                    )

                    st.progress(
                        min(max(probability, 0.0), 1.0),
                        text=f"Estimated risk score: {probability * 100:.1f}%",
                    )

                    st.subheader("What caused this prediction (patient-specific reasons)")
                    st.caption(
                        f"Exact SHAP values: a healthy reference person scores **{reference_risk * 100:.1f}%**. "
                        "Each input adds or removes points, and together they add up exactly to this patient's "
                        f"**{probability * 100:.1f}%** (effects of inputs acting together are shared fairly)."
                    )
                    risk_drivers = reasons_df[reasons_df["Risk impact (% pts)"] >= 0.5]
                    protective_drivers = reasons_df[
                        reasons_df["Risk impact (% pts)"] <= -0.5
                    ]

                    if not risk_drivers.empty:
                        st.markdown("**Factors increasing risk:**")
                        for _, row in risk_drivers.head(5).iterrows():
                            st.markdown(
                                f"- **{row['Feature']} = `{row['Entered value']}`** "
                                f"(`+{row['Risk impact (% pts)']:.1f}%` pts): "
                                f"{row['Why it matters']}"
                            )
                    else:
                        st.markdown(
                            "**No strong risk-increasing factors** were identified compared to the low-risk baseline."
                        )

                    if not protective_drivers.empty:
                        st.markdown("**Protective / risk-lowering factors:**")
                        for _, row in protective_drivers.head(3).iterrows():
                            st.markdown(
                                f"- **{row['Feature']} = `{row['Entered value']}`** "
                                f"(`{row['Risk impact (% pts)']:.1f}%` pts): "
                                f"{row['Why it matters']}"
                            )

                    if int(resting_bp) == 0 or int(cholesterol) == 0:
                        st.info(
                            "You entered `0` for resting BP or cholesterol; the pipeline automatically replaced `0` with `NaN` and estimated it from similar training patients via `KNNImputer`.",
                            title="Missing measurement imputed",
                            icon=":material/info:",
                        )

                    st.dataframe(
                        reasons_df,
                        column_config={
                            "Risk impact (% pts)": st.column_config.NumberColumn(
                                "Risk impact (% pts)",
                                format="%+.1f%%",
                            )
                        },
                        hide_index=True,
                        alt="Feature-by-feature contribution breakdown explaining the patient's prediction",
                    )

if bulk_tab.open:
    with bulk_tab:
        st.subheader("Bulk heart disease prediction")
        st.warning(
            "Please ensure that the uploaded CSV file has the correct columns: "
            f"`{', '.join(REQUIRED_COLUMNS)}`.",
            title="Check CSV columns before uploading",
            icon=":material/warning:",
        )

        if SAMPLE_CSV_PATH.is_file():
            st.download_button(
                "Download sample CSV (12 test patients)",
                data=SAMPLE_CSV_PATH.read_bytes(),
                file_name="sample_patients_bulk.csv",
                mime="text/csv",
                icon=":material/download:",
                key="download_sample_csv",
            )

        uploaded_file = st.file_uploader(
            "Upload patient CSV file",
            type=["csv"],
            help="Drag and drop a CSV file here or browse from your computer (limit 200 MB per file).",
            key="bulk_csv_uploader",
        )

        bulk_submitted = st.button(
            "Predict for all patients",
            type="primary",
            icon=":material/health_and_safety:",
            width="stretch",
            key="bulk_submit",
        )

        if uploaded_file is None:
            st.session_state.pop("bulk_prediction_state", None)

        if bulk_submitted:
            if uploaded_file is None:
                st.error(
                    "Please upload a CSV file before clicking predict.",
                    title="No CSV file uploaded",
                    icon=":material/error:",
                )
            else:
                try:
                    uploaded_file.seek(0)
                    raw_bulk_df = pd.read_csv(uploaded_file)
                except Exception as exc:
                    st.error(
                        f"Could not read the uploaded CSV file: {exc}",
                        title="Invalid CSV file",
                        icon=":material/error:",
                    )
                    raw_bulk_df = None

                if raw_bulk_df is not None:
                    missing_cols = [
                        col
                        for col in REQUIRED_COLUMNS
                        if col not in raw_bulk_df.columns
                    ]
                    if raw_bulk_df.empty:
                        st.error(
                            "The uploaded CSV file has no patient rows.",
                            title="Empty CSV file",
                            icon=":material/error:",
                        )
                    elif missing_cols:
                        st.error(
                            "Missing required columns: "
                            f"`{', '.join(missing_cols)}`. Please fix the CSV headers and try again.",
                            title="Incorrect CSV columns",
                            icon=":material/error:",
                        )
                    else:
                        with st.skeleton(height=300):
                            pipeline = load_pipeline()
                            try:
                                bulk_results_df = run_bulk_predictions(
                                    pipeline, raw_bulk_df
                                )
                            except Exception as exc:
                                st.error(
                                    f"Prediction failed. Please verify column data types and category values ({exc}).",
                                    title="Prediction error",
                                    icon=":material/error:",
                                )
                            else:
                                st.session_state["bulk_prediction_state"] = {
                                    "file_id": (uploaded_file.name, uploaded_file.size),
                                    "results_df": bulk_results_df,
                                }

        saved_bulk = st.session_state.get("bulk_prediction_state")
        if (
            uploaded_file is not None
            and saved_bulk is not None
            and saved_bulk.get("file_id") == (uploaded_file.name, uploaded_file.size)
        ):
            results_df = saved_bulk["results_df"]
            total_count = len(results_df)
            at_risk_count = int((results_df["Predicted_HeartDisease"] == 1).sum())
            low_risk_count = total_count - at_risk_count
            at_risk_pct = 100.0 * at_risk_count / total_count
            low_risk_pct = 100.0 * low_risk_count / total_count

            with st.container(border=True):
                st.subheader("Bulk prediction results")
                col_total, col_risk, col_low = st.columns(3)
                col_total.metric(
                    "Total patients",
                    f"{total_count}",
                    border=True,
                    height="stretch",
                )
                col_risk.metric(
                    "At risk (1)",
                    f"{at_risk_count} ({at_risk_pct:.1f}%)",
                    border=True,
                    height="stretch",
                )
                col_low.metric(
                    "Low risk (0)",
                    f"{low_risk_count} ({low_risk_pct:.1f}%)",
                    border=True,
                    height="stretch",
                )

                st.dataframe(
                    results_df,
                    column_config={
                        "HeartDisease_Risk (%)": st.column_config.NumberColumn(
                            "Risk probability",
                            format="%.1f%%",
                        )
                    },
                    hide_index=True,
                    alt="Bulk heart disease prediction results for all uploaded patients",
                )

                report_bytes = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download result report (CSV)",
                    data=report_bytes,
                    file_name="heart_disease_bulk_predictions.csv",
                    mime="text/csv",
                    type="primary",
                    icon=":material/download:",
                    width="stretch",
                    key="download_bulk_report",
                )

if model_info_tab.open:
    with model_info_tab:
        config = load_json_if_exists(str(SELECTED_MODEL_PATH))
        if config is None:
            st.warning(
                f"`{SELECTED_MODEL_PATH}` not found. Run `python model_selection.py` and `python save_model.py`.",
                title="Model report missing",
                icon=":material/warning:",
            )
            st.stop()

        model_name = str(config["model"])
        threshold_pct = float(config["threshold"]) * 100
        target_recall_pct = float(config.get("target_recall", 0.97)) * 100
        params_text = ", ".join(f"`{k}={v}`" for k, v in config["params"].items())

        st.subheader("Selected model overview")
        with st.container(border=True):
            st.markdown(
                f"**Selected model:** `{model_name}` (wrapped in `FixedThresholdClassifier`)"
            )
            st.table(
                {
                    "Tuned settings": params_text,
                    "Calibration": (
                        f"`CalibratedClassifierCV(method='{config['calibration']}', cv=5)` - risk % matches observed disease rates"
                        if config.get("calibration") else "None (raw model probabilities)"
                    ),
                    "Safety decision threshold": f"`{config['threshold']:.2f}` (`{threshold_pct:.0f}%`, chosen by cross-validation to catch `>= {target_recall_pct:.0f}%` of sick patients)",
                    "How it was chosen": "Nested cross-validation on the 734 training patients: all 6 candidate models tuned and thresholded fairly, winner by mean F2-score. The test set was not used for any decision.",
                    "Preprocessing bundled": "`replace_invalid_zeros` -> `StandardScaler` + `KNNImputer(k=5)` + `OrdinalEncoder` (Sex, ExerciseAngina, ST_Slope) + `OneHotEncoder` (ChestPainType, RestingECG)",
                    "Saved artifact": "`models/heart_disease_pipeline.joblib`",
                },
                border="horizontal",
                width="content",
                alt="Selected model, tuned settings, decision threshold, selection method, and saved artifact",
            )

        test = config.get("test_set", {})
        st.subheader("Held-out test set results (n = 184, used once at the end)")
        if test:
            row1 = st.columns(3)
            row1[0].metric("Recall (sick patients caught)", f"{test['Recall'] * 100:.1f}%", border=True, height="stretch")
            row1[1].metric("Specificity (healthy cleared)", f"{test['Specificity'] * 100:.1f}%", border=True, height="stretch")
            row1[2].metric("Accuracy", f"{test['Accuracy'] * 100:.1f}%", border=True, height="stretch")
            row2 = st.columns(3)
            row2[0].metric("Precision", f"{test['Precision'] * 100:.1f}%", border=True, height="stretch")
            row2[1].metric("F2-score", f"{test['F2']:.3f}", border=True, height="stretch")
            row2[2].metric("ROC-AUC", f"{test['ROC_AUC']:.3f}", border=True, height="stretch")
            if "FN" in test:
                st.caption(
                    f"At the {threshold_pct:.0f}% threshold: {test['FN']} missed heart disease cases out of "
                    f"{test['n_positive']}, and {test['FP']} false alarms out of {test['n_negative']} healthy patients."
                )
            ci = config.get("test_set_ci", {})
            if ci:
                def _fmt(metric: str) -> str:
                    lo, hi = ci[metric]["low"], ci[metric]["high"]
                    if metric in ("F2", "ROC_AUC"):
                        return f"{lo:.3f}–{hi:.3f}"
                    return f"{lo * 100:.1f}–{hi * 100:.1f}%"

                labels = {"Recall": "Recall", "Specificity": "Specificity", "Accuracy": "Accuracy",
                          "Precision": "Precision", "F2": "F2", "ROC_AUC": "ROC-AUC"}
                st.caption(
                    "**95% confidence ranges** (the test set has only 184 patients, so each result is uncertain): "
                    + " · ".join(f"{name} {_fmt(key)}" for key, name in labels.items() if key in ci)
                )

        summary_df = load_csv_if_exists(str(NESTED_CV_SUMMARY_PATH))
        if summary_df is not None and not summary_df.empty:
            st.subheader(f"All {len(summary_df)} candidate models (nested cross-validation)")
            st.caption(
                "Honest estimates: every model was tuned and given its own threshold without seeing the patients it was scored on. "
                "Mean over 5 outer folds; totals are summed over all 734 training patients."
            )
            cols = ["Model", "F2_mean", "F2_std", "Recall_mean", "Specificity_mean", "Accuracy_mean", "ROC_AUC_mean", "FN_total", "FP_total"]
            st.dataframe(
                summary_df[[c for c in cols if c in summary_df.columns]],
                column_config={
                    "F2_mean": st.column_config.NumberColumn("F2 (mean)", format="%.4f"),
                    "F2_std": st.column_config.NumberColumn("F2 (std)", format="%.4f"),
                    "Recall_mean": st.column_config.NumberColumn("Recall", format="%.4f"),
                    "Specificity_mean": st.column_config.NumberColumn("Specificity", format="%.4f"),
                    "Accuracy_mean": st.column_config.NumberColumn("Accuracy", format="%.4f"),
                    "ROC_AUC_mean": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                    "FN_total": st.column_config.NumberColumn("Missed"),
                    "FP_total": st.column_config.NumberColumn("False alarms"),
                },
                hide_index=True,
                alt="Nested cross-validation comparison of all five candidate models",
            )

        st.subheader("Feature importance")
        st.info(
            "**Permutation feature importance** (`n_repeats=20` on the held-out test set) measures how much `ROC-AUC` drops "
            "when each original input is randomly shuffled. It treats the whole pipeline as a black box, so it works for any "
            "model type and reports one score per input (not per one-hot column).",
            title=f"How feature importance is measured for the {model_name}",
            icon=":material/info:",
        )

        imp_df = load_csv_if_exists(str(IMPORTANCE_PATH))
        if imp_df is not None and not imp_df.empty:
            chart_df = imp_df.sort_values(by="ROC_AUC_Importance", ascending=True).copy()
            chart_df["ROC_AUC_Importance"] = chart_df["ROC_AUC_Importance"].round(4)
            top_three = ", ".join(imp_df.sort_values("ROC_AUC_Importance", ascending=False)["Feature"].head(3))

            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 120, "right": 30, "top": 20, "bottom": 40},
                    "dataset": {"source": chart_df[["Feature", "ROC_AUC_Importance"]]},
                    "xAxis": {"type": "value", "name": "Mean ROC-AUC drop"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "ROC-AUC drop",
                            "encode": {"x": "ROC_AUC_Importance", "y": "Feature"},
                        }
                    ],
                },
                height=60 + 28 * len(chart_df),
                alt=f"Permutation feature importance of the {model_name} showing {top_three} as the top predictors",
            )

            st.dataframe(
                imp_df,
                column_config={
                    "ROC_AUC_Importance": st.column_config.NumberColumn("ROC-AUC Importance", format="%.4f"),
                    "ROC_AUC_Std": st.column_config.NumberColumn("ROC-AUC Std", format="%.4f"),
                    "Recall_Importance": st.column_config.NumberColumn("Recall Importance", format="%.4f"),
                    "Recall_Std": st.column_config.NumberColumn("Recall Std", format="%.4f"),
                },
                hide_index=True,
                alt=f"Permutation feature importance table for the {model_name} across ROC-AUC and Recall",
            )
        else:
            st.warning(
                f"Permutation importance file not found at `{IMPORTANCE_PATH}`. Run `python save_model.py`.",
                title="Feature importance data missing",
                icon=":material/warning:",
            )

        shap_df = load_csv_if_exists(str(SHAP_IMPORTANCE_PATH))
        if shap_df is not None and not shap_df.empty:
            st.subheader("SHAP: average impact on a patient's risk")
            st.caption(
                "Exact SHAP values for the 184 held-out test patients (the same method used for each prediction above). "
                "Mean |SHAP| = how many risk points an input moves a typical patient, compared with a healthy reference person."
            )
            shap_chart = shap_df.sort_values("Mean_Abs_SHAP", ascending=True).copy()
            shap_chart["Risk points"] = (shap_chart["Mean_Abs_SHAP"] * 100).round(2)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 120, "right": 30, "top": 20, "bottom": 40},
                    "dataset": {"source": shap_chart[["Feature", "Risk points"]]},
                    "xAxis": {"type": "value", "name": "Mean |SHAP| (risk points)"},
                    "yAxis": {"type": "category"},
                    "series": [{"type": "bar", "name": "Risk points", "encode": {"x": "Risk points", "y": "Feature"}}],
                },
                height=60 + 28 * len(shap_chart),
                alt="Mean absolute SHAP value per input, showing ST_Slope and ChestPainType as the largest contributors",
            )

        fair_df = load_csv_if_exists(str(FAIRNESS_PATH))
        if fair_df is not None and not fair_df.empty:
            st.subheader("Fairness check: women vs men and across ages")
            st.caption(
                "Every patient scored by a model that never saw them (5x5 repeated cross-validation on all 918 patients), "
                "with the deployed settings. Ranges are 95% Wilson intervals; small groups have wide ranges."
            )
            view = pd.DataFrame({
                "Group": fair_df["Group"],
                "Sick / healthy": fair_df["Sick"].astype(str) + " / " + fair_df["Healthy"].astype(str),
                "Sick caught (recall)": [f"{r:.1%} ({lo:.0%}-{hi:.0%})" for r, lo, hi in zip(fair_df["Recall"], fair_df["Recall_Low"], fair_df["Recall_High"])],
                "Healthy cleared (specificity)": [f"{r:.1%} ({lo:.0%}-{hi:.0%})" for r, lo, hi in zip(fair_df["Specificity"], fair_df["Specificity_Low"], fair_df["Specificity_High"])],
                "Predicted risk (avg)": [f"{v:.1%}" for v in fair_df["Mean_Predicted_Risk"]],
                "Observed disease rate": [f"{v:.1%}" for v in fair_df["Observed_Disease_Rate"]],
            })
            st.dataframe(view, hide_index=True, alt="Recall, specificity and calibration by sex and age group")
            g = fair_df.set_index("Group")
            if {"Women", "Men", "65+"}.issubset(g.index):
                group_rows = g.drop(index="All patients", errors="ignore")
                st.info(
                    f"**Findings.** Sick patients are caught at a similar rate in every group "
                    f"({group_rows['Recall'].min():.0%}-{group_rows['Recall'].max():.0%}); women's {g.loc['Women', 'Recall']:.1%} "
                    f"rests on only {int(g.loc['Women', 'Sick'])} sick women, and its range overlaps the others. "
                    f"Women's risk is **over-estimated** on average (predicted {g.loc['Women', 'Mean_Predicted_Risk']:.1%} vs "
                    f"{g.loc['Women', 'Observed_Disease_Rate']:.1%} observed): this errs on the side of caution, and recalibrating "
                    "women separately would lower their already-lowest catch rate, so it was not done. "
                    f"Older patients carry most false alarms (about {1 - g.loc['65+', 'Specificity']:.0%} of healthy patients "
                    "aged 65+ are flagged), while their risk percentages remain accurate.",
                    icon=":material/balance:",
                )
