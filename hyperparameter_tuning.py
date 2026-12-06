"""Hyperparameter tuning for the selected Support Vector Machine using GridSearchCV."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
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
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from data_preprocessing import (
    TARGET_COLUMN,
    build_preprocessor,
    clean_data,
    load_data,
)
from model_training import POSITIVE_CLASS_WEIGHT, tune_threshold


def load_raw_train_test_split(
    filepath: str | Path = "heart.csv",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load cleaned data and split into raw train/test sets matching preprocessing."""
    cleaned_df = clean_data(load_data(filepath))
    X = cleaned_df.drop(columns=[TARGET_COLUMN])
    y = cleaned_df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X, y, X_train, X_test, y_train, y_test


def build_search_grid() -> list[dict[str, object]]:
    """Return a focused hyperparameter search grid for RBF and linear SVC kernels."""
    class_weights = [{0: 1, 1: 1}, {0: 1, 1: 1.5}, {0: 1, 1: 2}]
    return [
        {
            "svc__kernel": ["rbf"],
            "svc__C": [0.5, 1.0, 2.0, 5.0],
            "svc__gamma": ["scale", 0.01, 0.05, 0.1],
            "svc__class_weight": class_weights,
        },
        {
            "svc__kernel": ["linear"],
            "svc__C": [0.1, 1.0, 5.0],
            "svc__class_weight": [{0: 1, 1: 1}, {0: 1, 1: 2}],
        },
    ]


def run_svm_grid_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = 5,
    random_state: int = 42,
) -> GridSearchCV:
    """Run leakage-free 5-fold Stratified GridSearchCV optimizing F2-score."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("svc", SVC(random_state=random_state)),
        ]
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
    }
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=build_search_grid(),
        scoring=scoring,
        refit="roc_auc",
        cv=cv,
        n_jobs=1,
        return_train_score=False,
    )
    search.fit(X_train, y_train)
    return search


def build_calibrated_threshold_pipeline(
    svc_params: dict[str, object],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_recall: float = 0.95,
    cv_folds: int = 5,
    random_state: int = 42,
) -> tuple[Pipeline, float]:
    """Calibrate SVC, tune probability threshold on X_train CV, and fit full X_train."""
    calibrated_svc = CalibratedClassifierCV(
        SVC(**svc_params, random_state=random_state),
        cv=3,
        ensemble=False,
    )
    unthresholded_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", calibrated_svc),
        ]
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    oof_probs = cross_val_predict(
        unthresholded_pipe,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    tuned_threshold = tune_threshold(y_train, oof_probs, target_recall=target_recall)

    final_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                FixedThresholdClassifier(
                    estimator=calibrated_svc,
                    threshold=tuned_threshold,
                ),
            ),
        ]
    )
    final_pipe.fit(X_train, y_train)
    return final_pipe, tuned_threshold


def evaluate_on_test_and_repeated_cv(
    label: str,
    pipe: Pipeline,
    threshold: float,
    X_full: pd.DataFrame,
    y_full: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
) -> dict[str, float | int | str]:
    """Evaluate a fitted pipeline on X_test and 5x5 Repeated Stratified CV."""
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    del tn, tp

    rskf = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=5, random_state=random_state
    )
    scoring = {
        "accuracy": "accuracy",
        "recall": make_scorer(recall_score, zero_division=0),
        "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
        "roc_auc": "roc_auc",
    }
    cv_scores = cross_validate(pipe, X_full, y_full, cv=rskf, scoring=scoring)

    return {
        "Variant": label,
        "Threshold": threshold,
        "Test_Accuracy": accuracy_score(y_test, y_pred),
        "Test_Precision": precision_score(y_test, y_pred, zero_division=0),
        "Test_Recall": recall_score(y_test, y_pred, zero_division=0),
        "Test_F1": f1_score(y_test, y_pred, zero_division=0),
        "Test_F2": fbeta_score(y_test, y_pred, beta=2, zero_division=0),
        "Test_ROC_AUC": roc_auc_score(y_test, y_prob),
        "Test_FN": int(fn),
        "Test_FP": int(fp),
        "CV25_Accuracy": float(cv_scores["test_accuracy"].mean()),
        "CV25_Recall": float(cv_scores["test_recall"].mean()),
        "CV25_F2": float(cv_scores["test_f2"].mean()),
        "CV25_ROC_AUC": float(cv_scores["test_roc_auc"].mean()),
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for SVM hyperparameter tuning."""
    parser = argparse.ArgumentParser(
        description="Tune SVM hyperparameters using GridSearchCV."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="heart.csv",
        help="Path to raw CSV dataset (default: heart.csv).",
    )
    parser.add_argument(
        "--target-recall",
        type=float,
        default=0.95,
        help="Minimum CV recall target for probability thresholding (default: 0.95).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Directory to save tuned model and tuning tables (default: models).",
    )
    return parser.parse_args()


def main() -> None:
    """Run GridSearchCV for SVM, compare baseline vs tuned, and save artifacts."""
    args = parse_args()
    X_full, y_full, X_train, X_test, y_train, y_test = load_raw_train_test_split(
        args.input
    )

    search = run_svm_grid_search(X_train, y_train)
    best_svc_params = {
        key.replace("svc__", ""): val for key, val in search.best_params_.items()
    }

    print("=== GridSearchCV Best SVM Parameters (Refit Metric: ROC-AUC) ===")
    print(f"Best Params: {best_svc_params}")
    print(f"Best 5-Fold CV ROC-AUC: {search.best_score_:.4f}")

    cv_results_df = pd.DataFrame(search.cv_results_)[
        [
            "rank_test_roc_auc",
            "param_svc__kernel",
            "param_svc__C",
            "param_svc__gamma",
            "param_svc__class_weight",
            "mean_test_roc_auc",
            "mean_test_f2",
            "mean_test_recall",
            "mean_test_precision",
            "mean_test_accuracy",
        ]
    ].sort_values(by="rank_test_roc_auc")

    baseline_pipe, baseline_thresh = build_calibrated_threshold_pipeline(
        {"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": POSITIVE_CLASS_WEIGHT},
        X_train,
        y_train,
        target_recall=args.target_recall,
    )
    tuned_pipe, tuned_thresh = build_calibrated_threshold_pipeline(
        best_svc_params,
        X_train,
        y_train,
        target_recall=args.target_recall,
    )

    comparison_df = pd.DataFrame(
        [
            evaluate_on_test_and_repeated_cv(
                "Baseline SVM (C=1.0, rbf)",
                baseline_pipe,
                baseline_thresh,
                X_full,
                y_full,
                X_test,
                y_test,
            ),
            evaluate_on_test_and_repeated_cv(
                "GridSearch Tuned SVM",
                tuned_pipe,
                tuned_thresh,
                X_full,
                y_full,
                X_test,
                y_test,
            ),
        ]
    )

    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print("\n=== Top 10 GridSearchCV Combinations (5-Fold CV on X_train) ===")
        print(cv_results_df.head(10).round(4).to_string(index=False))

        print("\n=== Baseline SVM vs GridSearch Tuned SVM ===")
        print(comparison_df.round(4).to_string(index=False))

    tuned_preds = tuned_pipe.predict(X_test)
    print(f"\n=== Tuned SVM Test Confusion Matrix (threshold={tuned_thresh:.2f}) ===")
    print(confusion_matrix(y_test, tuned_preds))
    print("\nClassification Report:")
    print(
        classification_report(
            y_test, tuned_preds, target_names=["No Disease (0)", "Heart Disease (1)"]
        )
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv_results_df.to_csv(out_dir / "svm_gridsearch_results.csv", index=False)
    comparison_df.to_csv(out_dir / "svm_tuning_comparison.csv", index=False)
    joblib.dump(tuned_pipe, out_dir / "best_tuned_svm_pipeline.joblib")
    print(f"Saved GridSearch results & tuned pipeline to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
