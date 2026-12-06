"""Cost-sensitive model training with probability threshold tuning for Heart Disease."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    FixedThresholdClassifier,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_preprocessing import TARGET_COLUMN, preprocess_data

# Penalize False Negatives (missing HeartDisease=1) 2x more than False Positives.
# Using explicit weights instead of "balanced" because class 1 is already 55.3%.
POSITIVE_CLASS_WEIGHT: dict[int, int] = {0: 1, 1: 2}
DEFAULT_TARGET_RECALL = 0.95


def load_train_test_split(
    train_path: str | Path = "processed/train_processed.csv",
    test_path: str | Path = "processed/test_processed.csv",
    raw_filepath: str | Path = "heart.csv",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load the 80/20 stratified train/test split and separate features from target.

    Uses the saved processed CSVs when available; otherwise runs preprocess_data
    to perform the stratified split and preprocessing pipeline.
    """
    train_file = Path(train_path)
    test_file = Path(test_path)

    if train_file.is_file() and test_file.is_file():
        train_df = pd.read_csv(train_file)
        test_df = pd.read_csv(test_file)
        X_train = train_df.drop(columns=[TARGET_COLUMN])
        y_train = train_df[TARGET_COLUMN]
        X_test = test_df.drop(columns=[TARGET_COLUMN])
        y_test = test_df[TARGET_COLUMN]
        return X_train, X_test, y_train, y_test

    X_train, X_test, y_train, y_test, _ = preprocess_data(
        filepath=raw_filepath,
        test_size=test_size,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def get_models(
    random_state: int = 42,
    class_weight: dict[int, int] | None = None,
) -> dict[str, BaseEstimator]:
    """Return the five candidate classification models with optional class weights."""
    weights = POSITIVE_CLASS_WEIGHT if class_weight is None else class_weight
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight=weights, random_state=random_state
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight=weights, random_state=random_state),
            cv=3,
            ensemble=False,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight=weights, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight=weights, random_state=random_state
        ),
        "KNN Classifier": KNeighborsClassifier(n_neighbors=5),
    }


def tune_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    target_recall: float = DEFAULT_TARGET_RECALL,
) -> float:
    """Select a decision threshold from training CV probabilities to hit target recall.

    Among thresholds achieving recall >= target_recall, chooses the one maximizing
    F2-score (and highest threshold on ties to limit unnecessary false alarms).
    """
    candidates = np.round(np.linspace(0.10, 0.90, 81), 2)
    best_meeting_target: tuple[float, float, float] | None = None
    best_fallback: tuple[float, float, float] | None = None

    for threshold in candidates:
        preds = (y_prob >= threshold).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        f2 = fbeta_score(y_true, preds, beta=2, zero_division=0)
        score_key = (f2, rec, float(threshold))

        if best_fallback is None or score_key > best_fallback:
            best_fallback = score_key
        if rec >= target_recall:
            if best_meeting_target is None or score_key > best_meeting_target:
                best_meeting_target = score_key

    chosen = best_meeting_target if best_meeting_target is not None else best_fallback
    assert chosen is not None
    return float(chosen[2])


def _confusion_counts(
    y_true: pd.Series, y_pred: np.ndarray
) -> tuple[int, int]:
    """Return (false_negatives, false_positives) from binary predictions."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    del tn, tp
    return int(fn), int(fp)


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv_folds: int = 5,
    target_recall: float = DEFAULT_TARGET_RECALL,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, BaseEstimator]]:
    """Train class-weighted models, tune probability thresholds on CV, and evaluate."""
    models = get_models(random_state=random_state)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    rows: list[dict[str, float | int | str]] = []
    trained_models: dict[str, BaseEstimator] = {}

    for name, base_model in models.items():
        oof_probs = cross_val_predict(
            base_model,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
        )[:, 1]
        tuned_threshold = tune_threshold(
            y_train, oof_probs, target_recall=target_recall
        )
        cv_tuned_preds = (oof_probs >= tuned_threshold).astype(int)

        tuned_model = FixedThresholdClassifier(
            estimator=base_model, threshold=tuned_threshold
        )
        tuned_model.fit(X_train, y_train)

        test_probs = tuned_model.predict_proba(X_test)[:, 1]
        default_preds = (test_probs >= 0.50).astype(int)
        tuned_preds = tuned_model.predict(X_test)

        fn_default, _ = _confusion_counts(y_test, default_preds)
        fn_tuned, fp_tuned = _confusion_counts(y_test, tuned_preds)

        rows.append(
            {
                "Model": name,
                "Threshold": tuned_threshold,
                "Accuracy": accuracy_score(y_test, tuned_preds),
                "Precision": precision_score(y_test, tuned_preds, zero_division=0),
                "Recall": recall_score(y_test, tuned_preds, zero_division=0),
                "F1-score": f1_score(y_test, tuned_preds, zero_division=0),
                "F2-score": fbeta_score(y_test, tuned_preds, beta=2, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, test_probs),
                "FN_Default_0.5": fn_default,
                "FN_Tuned": fn_tuned,
                "FP_Tuned": fp_tuned,
                "CV_Recall_Tuned": recall_score(
                    y_train, cv_tuned_preds, zero_division=0
                ),
                "CV_ROC_AUC": roc_auc_score(y_train, oof_probs),
            }
        )
        trained_models[name] = tuned_model

    results_df = (
        pd.DataFrame(rows)
        .sort_values(by=["F2-score", "Recall", "ROC-AUC"], ascending=False)
        .reset_index(drop=True)
    )
    return results_df, trained_models


def print_evaluation_summary(
    results_df: pd.DataFrame,
    trained_models: dict[str, BaseEstimator],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> str:
    """Print model comparison table and detailed test-set report for the best model."""
    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print(
            "\n=== Cost-Sensitive & Threshold-Tuned Comparison (Sorted by F2-score) ==="
        )
        display_df = results_df.copy()
        float_cols = [
            c
            for c in display_df.columns
            if c not in {"Model", "FN_Default_0.5", "FN_Tuned", "FP_Tuned"}
        ]
        display_df[float_cols] = display_df[float_cols].round(4)
        print(display_df.to_string(index=False))

    best_name = str(results_df.loc[0, "Model"])
    best_threshold = float(results_df.loc[0, "Threshold"])
    best_model = trained_models[best_name]
    best_pred = best_model.predict(X_test)

    print(f"\n=== Best Model Details: {best_name} (threshold={best_threshold:.2f}) ===")
    print("Confusion Matrix (rows=actual [0,1], cols=predicted [0,1]):")
    print(confusion_matrix(y_test, best_pred))
    print("\nClassification Report:")
    print(
        classification_report(
            y_test, best_pred, target_names=["No Disease (0)", "Heart Disease (1)"]
        )
    )
    return best_name


def save_artifacts(
    results_df: pd.DataFrame,
    best_model: BaseEstimator,
    output_dir: str | Path = "models",
) -> tuple[Path, Path]:
    """Save the model comparison table and the best fitted threshold-tuned model."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = out_dir / "model_comparison.csv"
    model_path = out_dir / "best_model.joblib"

    results_df.to_csv(comparison_path, index=False)
    joblib.dump(best_model, model_path)
    return comparison_path, model_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for cost-sensitive model training and threshold tuning."""
    parser = argparse.ArgumentParser(
        description="Train and compare class-weighted, threshold-tuned models."
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of stratified CV folds on the training set (default: 5).",
    )
    parser.add_argument(
        "--target-recall",
        type=float,
        default=DEFAULT_TARGET_RECALL,
        help="Minimum CV recall target for probability threshold tuning (default: 0.95).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Directory to save model_comparison.csv and best_model.joblib (default: models).",
    )
    return parser.parse_args()


def main() -> None:
    """Load split data, train class-weighted & threshold-tuned models, and save best."""
    args = parse_args()
    X_train, X_test, y_train, y_test = load_train_test_split(
        random_state=args.random_state
    )

    print(
        f"Loaded split -> X_train: {X_train.shape}, X_test: {X_test.shape} | "
        f"class_weight={POSITIVE_CLASS_WEIGHT}, target_recall={args.target_recall:.2f}"
    )
    results_df, trained_models = train_and_evaluate_models(
        X_train,
        X_test,
        y_train,
        y_test,
        cv_folds=args.cv_folds,
        target_recall=args.target_recall,
        random_state=args.random_state,
    )
    best_name = print_evaluation_summary(results_df, trained_models, X_test, y_test)
    comparison_path, model_path = save_artifacts(
        results_df, trained_models[best_name], output_dir=args.output_dir
    )
    print(f"Saved comparison table: {comparison_path.resolve()}")
    print(f"Saved best model:       {model_path.resolve()}")


if __name__ == "__main__":
    main()
