"""Build, save, and verify the complete preprocessing + prediction joblib pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score, roc_auc_score
from sklearn.model_selection import FixedThresholdClassifier, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC

from data_preprocessing import (
    TARGET_COLUMN,
    build_preprocessor,
    load_data,
    replace_invalid_zeros,
)

DEFAULT_MODEL_PATH = Path("models/heart_disease_pipeline.joblib")
TUNED_SVC_PARAMS: dict[str, object] = {
    "kernel": "rbf",
    "C": 1.0,
    "gamma": 0.1,
    "class_weight": {0: 1, 1: 1},
}
TUNED_THRESHOLD = 0.15


def build_complete_pipeline(random_state: int = 42) -> Pipeline:
    """Create the complete end-to-end pipeline from raw CSV features to prediction."""
    calibrated_svc = CalibratedClassifierCV(
        SVC(**TUNED_SVC_PARAMS, random_state=random_state),
        cv=3,
        ensemble=False,
    )
    classifier = FixedThresholdClassifier(
        estimator=calibrated_svc,
        threshold=TUNED_THRESHOLD,
    )
    return Pipeline(
        steps=[
            ("zero_cleaner", FunctionTransformer(replace_invalid_zeros, validate=False)),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def train_and_save_pipeline(
    data_path: str | Path = "heart.csv",
    model_path: str | Path = DEFAULT_MODEL_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Path, pd.DataFrame, pd.Series]:
    """Fit the complete pipeline on the training split, save via joblib, and return test split."""
    raw_df = load_data(data_path).drop_duplicates()
    X = raw_df.drop(columns=[TARGET_COLUMN])
    y = raw_df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = build_complete_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    out_path = Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_path)
    return out_path, X_test, y_test


def load_saved_pipeline(model_path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the saved preprocessing + prediction pipeline without retraining."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved pipeline not found: {path.resolve()}")
    return joblib.load(path)


def predict_patients(
    patients_df: pd.DataFrame,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Load the saved pipeline and predict risk probabilities and classes for raw inputs."""
    pipeline = load_saved_pipeline(model_path)
    probs = pipeline.predict_proba(patients_df)[:, 1]
    preds = pipeline.predict(patients_df)

    result = patients_df.copy()
    result["HeartDisease_Probability"] = probs.round(4)
    result["Predicted_HeartDisease"] = preds
    result["Prediction_Label"] = result["Predicted_HeartDisease"].map(
        {0: "No Disease (0)", 1: "Heart Disease (1)"}
    )
    return result


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for saving and verifying the complete pipeline."""
    parser = argparse.ArgumentParser(
        description="Save and verify the complete Heart Disease joblib pipeline."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="heart.csv",
        help="Path to raw CSV dataset (default: heart.csv).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Destination path for saved joblib pipeline.",
    )
    return parser.parse_args()


def main() -> None:
    """Save the complete pipeline, reload it from disk, and verify raw predictions."""
    args = parse_args()
    saved_path, X_test, y_test = train_and_save_pipeline(
        data_path=args.input,
        model_path=args.model_path,
    )
    size_kb = saved_path.stat().st_size / 1024.0
    print(f"Saved complete pipeline to: {saved_path.resolve()} ({size_kb:.1f} KB)")

    # Reload from disk (no retraining) and evaluate on raw X_test (including raw 0s).
    reloaded = load_saved_pipeline(saved_path)
    y_pred = reloaded.predict(X_test)
    y_prob = reloaded.predict_proba(X_test)[:, 1]

    print("\n=== Reloaded Pipeline Verification on Raw X_test ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Recall:   {recall_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, y_prob):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Verify raw sample prediction including a row with Cholesterol == 0.
    zero_chol_rows = X_test[X_test["Cholesterol"] == 0].head(2)
    normal_rows = X_test[X_test["Cholesterol"] > 0].head(3)
    sample_raw = pd.concat([normal_rows, zero_chol_rows])
    sample_preds = predict_patients(sample_raw, model_path=saved_path)
    sample_preds["Actual_HeartDisease"] = y_test.loc[sample_raw.index]

    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print("\n=== Sample Raw Predictions (Reloaded via joblib) ===")
        print(
            sample_preds[
                [
                    "Age",
                    "Sex",
                    "ChestPainType",
                    "RestingBP",
                    "Cholesterol",
                    "ST_Slope",
                    "HeartDisease_Probability",
                    "Predicted_HeartDisease",
                    "Actual_HeartDisease",
                ]
            ]
        )


if __name__ == "__main__":
    main()
