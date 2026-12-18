"""Build, save, and verify the complete preprocessing + prediction joblib pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import FixedThresholdClassifier, train_test_split
from sklearn.pipeline import Pipeline

from data_preprocessing import TARGET_COLUMN, load_data
from model_selection import (
    SELECTED_MODEL_PATH,
    build_pipeline,
    estimator_from_config,
    load_selected_model,
)

DEFAULT_MODEL_PATH = Path("models/heart_disease_pipeline.joblib")
IMPORTANCE_PATH = Path("models/permutation_importance.csv")


def build_complete_pipeline(
    random_state: int = 42,
    config_path: str | Path = SELECTED_MODEL_PATH,
) -> Pipeline:
    """Create the end-to-end pipeline for the model chosen by model_selection.py.

    The model type, hyperparameters and decision threshold all come from
    selected_model.json, so nothing is copied by hand.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `python model_selection.py` first to choose the model."
        )
    config = load_selected_model(path)
    estimator = estimator_from_config(config, random_state=random_state)
    classifier = FixedThresholdClassifier(
        estimator=estimator, threshold=float(config["threshold"])
    )
    pipeline = build_pipeline(classifier)
    return pipeline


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


def record_deployed_test_results(
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    config_path: str | Path = SELECTED_MODEL_PATH,
) -> dict[str, float]:
    """Write the saved pipeline's held-out test metrics into selected_model.json.

    The apps read this block, so the numbers they display always belong to the
    model file actually being served.
    """
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    test = {
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "F2": fbeta_score(y_test, y_pred, beta=2, zero_division=0),
        "Accuracy": accuracy_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
        "TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp),
        "n_positive": int(tp + fn), "n_negative": int(tn + fp),
    }
    path = Path(config_path)
    config = json.loads(path.read_text(encoding="utf-8"))
    config["test_set"] = {k: float(v) if isinstance(v, float) else v for k, v in test.items()}
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return test


def compute_permutation_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """How much ROC-AUC and recall drop when each raw input column is shuffled.

    Works for any model type, because it treats the whole pipeline as a black box
    and shuffles the original 11 inputs (not the one-hot columns).
    """
    scores = {}
    for metric in ("roc_auc", "recall"):
        result = permutation_importance(
            pipeline, X_test, y_test, scoring=metric,
            n_repeats=n_repeats, random_state=random_state, n_jobs=-1,
        )
        scores[metric] = result
    return (
        pd.DataFrame(
            {
                "Feature": X_test.columns,
                "ROC_AUC_Importance": scores["roc_auc"].importances_mean,
                "ROC_AUC_Std": scores["roc_auc"].importances_std,
                "Recall_Importance": scores["recall"].importances_mean,
                "Recall_Std": scores["recall"].importances_std,
            }
        )
        .sort_values("ROC_AUC_Importance", ascending=False)
        .reset_index(drop=True)
    )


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

    record_deployed_test_results(y_test, y_pred, y_prob)
    importance = compute_permutation_importance(reloaded, X_test, y_test)
    importance.to_csv(IMPORTANCE_PATH, index=False)
    print(f"\nPermutation importance (held-out test set) saved to: {IMPORTANCE_PATH}")
    print(importance.round(4).to_string(index=False))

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
