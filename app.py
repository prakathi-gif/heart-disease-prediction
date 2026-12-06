"""Streamlit web application for Heart Disease risk prediction."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import pandas as pd
import streamlit as st

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

MODEL_PATH = Path("models/heart_disease_pipeline.joblib")
TUNING_COMPARISON_PATH = Path("models/svm_tuning_comparison.csv")
MODEL_COMPARISON_PATH = Path("models/model_comparison.csv")
IMPORTANCE_PATH = Path("models/svm_permutation_importance.csv")
SAMPLE_CSV_PATH = Path("sample_patients_bulk.csv")
DEFAULT_THRESHOLD = 0.15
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

HEALTHY_BASELINE: dict[str, int | float | str] = {
    "Age": 45,
    "Sex": "F",
    "ChestPainType": "ATA",
    "RestingBP": 120,
    "Cholesterol": 210,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "MaxHR": 165,
    "ExerciseAngina": "N",
    "Oldpeak": 0.0,
    "ST_Slope": "Up",
}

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
    """Load the saved preprocessing and tuned SVM pipeline once."""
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
    actual_prob: float,
) -> pd.DataFrame:
    """Estimate each input feature's risk contribution via single-feature counterfactuals."""
    rows: list[dict[str, object]] = []
    for feature, baseline_val in HEALTHY_BASELINE.items():
        cf_df = patient_df.copy()
        cf_df[feature] = baseline_val
        cf_prob = float(pipeline.predict_proba(cf_df)[0, 1])
        impact_pct = (actual_prob - cf_prob) * 100.0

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

    return (
        pd.DataFrame(rows)
        .sort_values(by="Risk impact (% pts)", ascending=False, key=lambda s: s.abs())
        .reset_index(drop=True)
    )


def run_bulk_predictions(
    pipeline: Pipeline, patients_df: pd.DataFrame
) -> pd.DataFrame:
    """Run batch predictions on an uploaded DataFrame and append result columns."""
    features_df = patients_df[REQUIRED_COLUMNS].copy()
    preds = pipeline.predict(features_df)
    probs = pipeline.predict_proba(features_df)[:, 1]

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


st.set_page_config(
    page_title="Heart disease risk prediction",
    page_icon=":material/cardiology:",
    layout="centered",
)

st.title("Heart disease risk prediction", anchor=False)
st.caption(
    "Clinical risk screening powered by your saved KNN-imputation and calibrated SVM pipeline."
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
                prediction = int(pipeline.predict(patient_df)[0])
                probability = float(pipeline.predict_proba(patient_df)[0, 1])
                reasons_df = explain_patient_prediction(
                    pipeline, patient_df, probability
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
                    risk_drivers = reasons_df[reasons_df["Risk impact (% pts)"] >= 0.5]
                    protective_drivers = reasons_df[
                        reasons_df["Risk impact (% pts)"] <= -0.5
                    ]

                    if not risk_drivers.empty:
                        st.markdown("**Factors increasing risk:**")
                        for _, row in risk_drivers.head(5).iterrows():
                            st.markdown(
                                f"- **{row['Feature']} = `{row['Entered value']}`** "
                                f"(`+{row['Risk impact (% pts)']:.1f}%` pts vs. healthy baseline): "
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
        st.subheader("Best model overview")
        with st.container(border=True):
            st.markdown(
                "**Best model:** `Support Vector Machine` "
                "(`CalibratedClassifierCV(SVC)` + `FixedThresholdClassifier`)"
            )
            st.table(
                {
                    "Kernel & hyperparameters": "`kernel='rbf'`, `C=1.0`, `gamma=0.1`, `class_weight={0: 1, 1: 1}`",
                    "Calibration": "`CalibratedClassifierCV(..., cv=3, ensemble=False)`",
                    "Safety decision threshold": "`0.15` (`15%`, tuned via 5-fold CV for `>= 95%` Recall)",
                    "Preprocessing bundled": "`replace_invalid_zeros` -> `StandardScaler` + `KNNImputer(k=5)` + `OrdinalEncoder`",
                    "Saved artifact": "`models/heart_disease_pipeline.joblib`",
                },
                border="horizontal",
                width="content",
                alt="Best model architecture, hyperparameters, and saved artifact details",
            )

        st.subheader("Selected evaluation metrics (held-out test set, n = 184)")
        tuning_df = load_csv_if_exists(str(TUNING_COMPARISON_PATH))
        if tuning_df is not None and not tuning_df.empty:
            best_row = tuning_df.iloc[-1]
            acc = float(best_row["Test_Accuracy"])
            prec = float(best_row["Test_Precision"])
            rec = float(best_row["Test_Recall"])
            f1 = float(best_row["Test_F1"])
            roc = float(best_row["Test_ROC_AUC"])
            fn_count = int(best_row["Test_FN"])
            fp_count = int(best_row["Test_FP"])
        else:
            acc, prec, rec, f1, roc = 0.8207, 0.7594, 0.9902, 0.8596, 0.9274
            fn_count, fp_count = 1, 32

        row1_c1, row1_c2, row1_c3 = st.columns(3)
        row1_c1.metric(
            "Accuracy",
            f"{acc * 100:.2f}%",
            border=True,
            height="stretch",
        )
        row1_c2.metric(
            "Precision",
            f"{prec * 100:.2f}%",
            border=True,
            height="stretch",
        )
        row1_c3.metric(
            "Recall (Sensitivity)",
            f"{rec * 100:.2f}%",
            border=True,
            height="stretch",
        )

        row2_c1, row2_c2 = st.columns(2)
        row2_c1.metric(
            "F1-score",
            f"{f1 * 100:.2f}%",
            border=True,
            height="stretch",
        )
        row2_c2.metric(
            "ROC-AUC",
            f"{roc * 100:.2f}%",
            border=True,
            height="stretch",
        )
        st.caption(
            f"Test confusion counts at threshold 0.15: {fn_count} missed heart disease case (FN) out of 102, and {fp_count} false alarms (FP) out of 82 healthy patients."
        )

        comparison_df = load_csv_if_exists(str(MODEL_COMPARISON_PATH))
        if comparison_df is not None and not comparison_df.empty:
            st.subheader("All 5 candidate models comparison (threshold-tuned)")
            display_cols = [
                c
                for c in [
                    "Model",
                    "Threshold",
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1-score",
                    "F2-score",
                    "ROC-AUC",
                    "FN_Tuned",
                    "FP_Tuned",
                ]
                if c in comparison_df.columns
            ]
            st.dataframe(
                comparison_df[display_cols],
                column_config={
                    "Threshold": st.column_config.NumberColumn(format="%.2f"),
                    "Accuracy": st.column_config.NumberColumn(format="%.4f"),
                    "Precision": st.column_config.NumberColumn(format="%.4f"),
                    "Recall": st.column_config.NumberColumn(format="%.4f"),
                    "F1-score": st.column_config.NumberColumn(format="%.4f"),
                    "F2-score": st.column_config.NumberColumn(format="%.4f"),
                    "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                },
                hide_index=True,
                alt="Comparison of all five candidate models across Accuracy, Precision, Recall, F1-score, F2-score, and ROC-AUC",
            )

        st.subheader("Feature importance")
        st.info(
            "Non-linear RBF-kernel SVM (`SVC(kernel='rbf')`) does not expose built-in `.feature_importances_` or linear `.coef_` attributes. "
            "Instead, **Permutation Feature Importance** (`n_repeats=20` on the held-out test set) measures how much `ROC-AUC` drops when each feature is randomly shuffled.",
            title="How feature importance is measured for RBF SVM",
            icon=":material/info:",
        )

        imp_df = load_csv_if_exists(str(IMPORTANCE_PATH))
        if imp_df is not None and not imp_df.empty:
            chart_df = imp_df.sort_values(
                by="ROC_AUC_Importance", ascending=True
            ).copy()
            chart_df["ROC_AUC_Importance"] = chart_df["ROC_AUC_Importance"].round(4)

            st.echarts_chart(
                {
                    "tooltip": {
                        "trigger": "axis",
                        "axisPointer": {"type": "shadow"},
                    },
                    "grid": {"left": 120, "right": 30, "top": 20, "bottom": 40},
                    "dataset": {
                        "source": chart_df[["Feature", "ROC_AUC_Importance"]]
                    },
                    "xAxis": {
                        "type": "value",
                        "name": "Mean ROC-AUC drop",
                    },
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "ROC-AUC drop",
                            "encode": {
                                "x": "ROC_AUC_Importance",
                                "y": "Feature",
                            },
                        }
                    ],
                },
                height=60 + 28 * len(chart_df),
                alt="Permutation feature importance of the tuned RBF SVM showing ST_Slope, Oldpeak, and ChestPainType as the top predictors",
            )

            st.dataframe(
                imp_df,
                column_config={
                    "ROC_AUC_Importance": st.column_config.NumberColumn(
                        "ROC-AUC Importance", format="%.4f"
                    ),
                    "ROC_AUC_Std": st.column_config.NumberColumn(
                        "ROC-AUC Std", format="%.4f"
                    ),
                    "Recall_Importance": st.column_config.NumberColumn(
                        "Recall Importance", format="%.4f"
                    ),
                    "Recall_Std": st.column_config.NumberColumn(
                        "Recall Std", format="%.4f"
                    ),
                },
                hide_index=True,
                alt="Permutation feature importance table for the tuned RBF SVM across ROC-AUC and Recall",
            )
        else:
            st.warning(
                f"Permutation importance file not found at `{IMPORTANCE_PATH}`.",
                title="Feature importance data missing",
                icon=":material/warning:",
            )
