"""Cross-validation consistency analysis across multiple train/validation splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    FixedThresholdClassifier,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from data_preprocessing import (
    TARGET_COLUMN,
    build_preprocessor,
    clean_data,
    load_data,
)
from model_training import get_models

SELECTED_SVM_THRESHOLD = 0.18


def load_clean_full_dataset(
    filepath: str | Path = "heart.csv",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load and clean the full dataset so preprocessing runs inside each CV fold."""
    cleaned_df = clean_data(load_data(filepath))
    X = cleaned_df.drop(columns=[TARGET_COLUMN])
    y = cleaned_df[TARGET_COLUMN]
    return X, y


def build_svm_pipeline(
    threshold: float = SELECTED_SVM_THRESHOLD,
    random_state: int = 42,
) -> Pipeline:
    """Build an end-to-end leakage-free pipeline for the selected SVM model."""
    svm_estimator = get_models(random_state=random_state)["Support Vector Machine"]
    tuned_svm = FixedThresholdClassifier(
        estimator=svm_estimator,
        threshold=threshold,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", tuned_svm),
        ]
    )


def _scoring_dict() -> dict[str, object]:
    """Return scoring metrics aligned with project objectives."""
    return {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
        "roc_auc": "roc_auc",
    }


def evaluate_svm_fold_by_fold(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    threshold: float = SELECTED_SVM_THRESHOLD,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate the selected SVM pipeline fold-by-fold and record FN/FP counts."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    base_pipe = build_svm_pipeline(threshold=threshold, random_state=random_state)
    rows: list[dict[str, float | int]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        pipe = clone(base_pipe)
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_val)
        y_prob = pipe.predict_proba(X_val)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
        del tn, tp

        rows.append(
            {
                "Fold": fold_idx,
                "Val_Size": len(y_val),
                "Positives": int(y_val.sum()),
                "Accuracy": accuracy_score(y_val, y_pred),
                "Precision": precision_score(y_val, y_pred, zero_division=0),
                "Recall": recall_score(y_val, y_pred, zero_division=0),
                "F1-score": f1_score(y_val, y_pred, zero_division=0),
                "F2-score": fbeta_score(y_val, y_pred, beta=2, zero_division=0),
                "ROC-AUC": roc_auc_score(y_val, y_prob),
                "FN": int(fn),
                "FP": int(fp),
            }
        )

    return pd.DataFrame(rows)


def evaluate_svm_repeated_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    n_repeats: int = 5,
    threshold: float = SELECTED_SVM_THRESHOLD,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run RepeatedStratifiedKFold on the selected SVM pipeline to assess stability."""
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    pipe = build_svm_pipeline(threshold=threshold, random_state=random_state)
    scores = cross_validate(pipe, X, y, cv=rskf, scoring=_scoring_dict())

    metrics = ["accuracy", "precision", "recall", "f1", "f2", "roc_auc"]
    summary_rows = []
    for metric in metrics:
        vals = scores[f"test_{metric}"]
        summary_rows.append(
            {
                "Metric": metric.upper(),
                "Mean": float(np.mean(vals)),
                "Std": float(np.std(vals)),
                "Min": float(np.min(vals)),
                "Max": float(np.max(vals)),
            }
        )
    return pd.DataFrame(summary_rows)


def compare_all_models_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare all 5 candidate models using end-to-end 5-fold CV (default 0.50 threshold)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = _scoring_dict()
    rows: list[dict[str, float | str]] = []

    for name, estimator in get_models(random_state=random_state).items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
        rows.append(
            {
                "Model": name,
                "CV_Accuracy_Mean": float(np.mean(scores["test_accuracy"])),
                "CV_Accuracy_Std": float(np.std(scores["test_accuracy"])),
                "CV_Recall_Mean": float(np.mean(scores["test_recall"])),
                "CV_Recall_Std": float(np.std(scores["test_recall"])),
                "CV_F2_Mean": float(np.mean(scores["test_f2"])),
                "CV_F2_Std": float(np.std(scores["test_f2"])),
                "CV_ROC_AUC_Mean": float(np.mean(scores["test_roc_auc"])),
                "CV_ROC_AUC_Std": float(np.std(scores["test_roc_auc"])),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(by=["CV_ROC_AUC_Mean", "CV_F2_Mean"], ascending=False)
        .reset_index(drop=True)
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for cross-validation consistency evaluation."""
    parser = argparse.ArgumentParser(
        description="Run Stratified K-Fold and Repeated CV consistency checks."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="heart.csv",
        help="Path to the raw CSV dataset (default: heart.csv).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=SELECTED_SVM_THRESHOLD,
        help="Decision threshold for the selected SVM model (default: 0.18).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Directory to save cross-validation result CSVs (default: models).",
    )
    return parser.parse_args()


def main() -> None:
    """Run 5-fold, 10-fold, and 5x5 repeated CV checks and save summaries."""
    args = parse_args()
    X, y = load_clean_full_dataset(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_5 = evaluate_svm_fold_by_fold(
        X, y, n_splits=5, threshold=args.threshold
    )
    folds_10 = evaluate_svm_fold_by_fold(
        X, y, n_splits=10, threshold=args.threshold
    )
    repeated_df = evaluate_svm_repeated_cv(
        X, y, n_splits=5, n_repeats=5, threshold=args.threshold
    )
    all_models_cv = compare_all_models_cv(X, y, n_splits=5)

    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print(
            f"\n=== Selected SVM (threshold={args.threshold:.2f}) — 5-Fold Stratified CV ==="
        )
        print(folds_5.round(4).to_string(index=False))
        print(
            f"5-Fold Mean ± Std -> "
            f"Accuracy: {folds_5['Accuracy'].mean():.4f} ± {folds_5['Accuracy'].std():.4f}, "
            f"Recall: {folds_5['Recall'].mean():.4f} ± {folds_5['Recall'].std():.4f}, "
            f"F2: {folds_5['F2-score'].mean():.4f} ± {folds_5['F2-score'].std():.4f}, "
            f"ROC-AUC: {folds_5['ROC-AUC'].mean():.4f} ± {folds_5['ROC-AUC'].std():.4f}, "
            f"Total FN: {folds_5['FN'].sum()}/{int(y.sum())}"
        )

        print(
            f"\n=== Selected SVM (threshold={args.threshold:.2f}) — 10-Fold Stratified CV ==="
        )
        print(folds_10.round(4).to_string(index=False))
        print(
            f"10-Fold Mean ± Std -> "
            f"Accuracy: {folds_10['Accuracy'].mean():.4f} ± {folds_10['Accuracy'].std():.4f}, "
            f"Recall: {folds_10['Recall'].mean():.4f} ± {folds_10['Recall'].std():.4f}, "
            f"F2: {folds_10['F2-score'].mean():.4f} ± {folds_10['F2-score'].std():.4f}, "
            f"ROC-AUC: {folds_10['ROC-AUC'].mean():.4f} ± {folds_10['ROC-AUC'].std():.4f}, "
            f"Total FN: {folds_10['FN'].sum()}/{int(y.sum())}"
        )

        print(
            f"\n=== Selected SVM (threshold={args.threshold:.2f}) — 5x5 Repeated Stratified CV (25 Splits) ==="
        )
        print(repeated_df.round(4).to_string(index=False))

        print("\n=== All 5 Models — End-to-End 5-Fold CV (Mean ± Std, Threshold=0.50) ===")
        print(all_models_cv.round(4).to_string(index=False))

    folds_5.to_csv(out_dir / "cv_svm_5fold.csv", index=False)
    folds_10.to_csv(out_dir / "cv_svm_10fold.csv", index=False)
    repeated_df.to_csv(out_dir / "cv_svm_repeated_5x5.csv", index=False)
    all_models_cv.to_csv(out_dir / "cv_all_models_5fold.csv", index=False)
    print(f"\nSaved cross-validation reports to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
