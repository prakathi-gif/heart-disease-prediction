"""Leakage-free model selection with nested cross-validation.

Every candidate model gets its own hyperparameter search and its own
recall-targeted decision threshold, all inside the training data. The test set
is touched exactly once, after the winner has been chosen, and only to report.

Outputs (in --output-dir, default models/):
  nested_cv_folds.csv    one row per (model, outer fold) with honest metrics
  nested_cv_summary.csv  mean and std per model, sorted by mean F2
  selected_model.json    winning model, its tuned settings and threshold;
                         save_model.py builds the deployed pipeline from it
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_preprocessing import (
    TARGET_COLUMN,
    build_preprocessor,
    load_data,
    replace_invalid_zeros,
)
SELECTED_MODEL_PATH = Path("models/selected_model.json")
CLASS_WEIGHTS = [None, {0: 1, 1: 1.5}, {0: 1, 1: 2}]
# Screening tool: missing a sick patient is the costliest error, so the decision
# threshold must catch at least this share of sick patients in cross-validation.
DEFAULT_TARGET_RECALL = 0.97


def tune_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    target_recall: float = DEFAULT_TARGET_RECALL,
) -> float:
    """Pick a decision threshold from out-of-fold probabilities.

    Among thresholds whose recall >= target_recall, choose the one with the best
    F2-score (highest threshold on ties, to limit false alarms). If none reaches
    the target, fall back to the best F2 overall.
    """
    candidates = np.round(np.linspace(0.10, 0.90, 81), 2)
    best_meeting_target: tuple[float, float, float] | None = None
    best_fallback: tuple[float, float, float] | None = None
    for threshold in candidates:
        preds = (y_prob >= threshold).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        f2 = fbeta_score(y_true, preds, beta=2, zero_division=0)
        key = (f2, rec, float(threshold))
        if best_fallback is None or key > best_fallback:
            best_fallback = key
        if rec >= target_recall and (best_meeting_target is None or key > best_meeting_target):
            best_meeting_target = key
    chosen = best_meeting_target if best_meeting_target is not None else best_fallback
    assert chosen is not None
    return float(chosen[2])


def build_search_estimator(name: str, random_state: int = 42) -> BaseEstimator:
    """Estimator used inside the grid search (scored by ROC-AUC only).

    The SVM is searched uncalibrated: sigmoid calibration is a monotonic rescaling
    of the decision function, so it cannot change ROC-AUC, and skipping it makes
    the search about 4x faster.
    """
    if name == "Support Vector Machine":
        return SVC(kernel="rbf", random_state=random_state)
    return build_estimator(name, random_state=random_state)


def build_estimator(
    name: str,
    params: dict[str, object] | None = None,
    random_state: int = 42,
) -> BaseEstimator:
    """Return the unfitted final estimator for a model name with the given settings."""
    params = params or {}
    if name == "Support Vector Machine":
        # Calibrated so predict_proba gives usable risk probabilities for thresholding.
        return CalibratedClassifierCV(
            SVC(**{"kernel": "rbf", **params}, random_state=random_state),
            cv=3,
            ensemble=False,
        )
    return _plain_estimator(name, random_state).set_params(**params)


def estimator_from_config(config: dict, random_state: int = 42) -> BaseEstimator:
    """Final estimator described by selected_model.json, including calibration.

    "calibration" (set by calibration_check.py) is None, "sigmoid" or
    "isotonic". When set, the model is wrapped in CalibratedClassifierCV so the
    risk percentages it outputs match observed disease rates.
    """
    estimator = build_estimator(str(config["model"]), config["params"], random_state)
    method = config.get("calibration")
    if method and str(config["model"]) != "Support Vector Machine":  # SVM is already calibrated
        estimator = CalibratedClassifierCV(estimator, method=method, cv=5, ensemble=True)
    return estimator


def _plain_estimator(name: str, random_state: int) -> BaseEstimator:
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, random_state=random_state)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=1)
    if name == "KNN Classifier":
        return KNeighborsClassifier()
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=random_state)
    if name == "Gradient Boosting":
        # scikit-learn's histogram-based boosting (same algorithm family as LightGBM).
        return HistGradientBoostingClassifier(max_iter=200, random_state=random_state)
    raise ValueError(f"Unknown model name: {name}")


def param_grid(name: str) -> dict[str, list] | list[dict[str, list]]:
    """Hyperparameter grid for a model, keys relative to the estimator itself."""
    if name == "Support Vector Machine":
        return [
            {
                "kernel": ["rbf"],
                "C": [0.5, 1.0, 2.0, 5.0],
                "gamma": ["scale", 0.01, 0.05, 0.1],
                "class_weight": CLASS_WEIGHTS,
            },
            {
                "kernel": ["linear"],
                "C": [0.1, 1.0, 5.0],
                "class_weight": CLASS_WEIGHTS,
            },
        ]
    if name == "Logistic Regression":
        return {"C": [0.01, 0.1, 0.3, 1.0, 3.0, 10.0], "class_weight": CLASS_WEIGHTS}
    if name == "Random Forest":
        return {
            "max_depth": [None, 5, 8],
            "min_samples_leaf": [1, 3, 5],
            "max_features": ["sqrt", 0.5],
            "class_weight": [None, {0: 1, 1: 2}],
        }
    if name == "KNN Classifier":
        return {
            "n_neighbors": [5, 7, 9, 11, 15, 21, 31],
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        }
    if name == "Decision Tree":
        return {
            "max_depth": [3, 4, 5, 6, 8, None],
            "min_samples_leaf": [1, 5, 10, 20],
            "class_weight": [None, {0: 1, 1: 2}],
        }
    if name == "Gradient Boosting":
        return {
            "learning_rate": [0.03, 0.1],
            "max_leaf_nodes": [7, 15, 31],
            "min_samples_leaf": [10, 20, 40],
            "l2_regularization": [0.0, 1.0],
            "class_weight": [None, {0: 1, 1: 2}],
        }
    raise ValueError(f"Unknown model name: {name}")


MODEL_NAMES = [
    "Support Vector Machine",
    "Logistic Regression",
    "Random Forest",
    "KNN Classifier",
    "Decision Tree",
    "Gradient Boosting",
]


def build_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Raw patient rows -> zero cleaning -> preprocessing -> estimator."""
    return Pipeline(
        steps=[
            ("zero_cleaner", FunctionTransformer(replace_invalid_zeros, validate=False)),
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def _prefixed_grid(name: str) -> dict[str, list] | list[dict[str, list]]:
    grid = param_grid(name)
    grids = grid if isinstance(grid, list) else [grid]
    prefixed = [{f"classifier__{k}": v for k, v in g.items()} for g in grids]
    return prefixed if isinstance(grid, list) else prefixed[0]


def tune_model(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int,
    target_recall: float,
    random_state: int,
) -> tuple[Pipeline, dict[str, object], float]:
    """Grid-search a model by ROC-AUC, then pick its threshold from out-of-fold probabilities.

    Returns (pipeline fitted on X, best params, threshold). Uses only X and y.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    search = GridSearchCV(
        build_pipeline(build_search_estimator(name, random_state)),
        param_grid=_prefixed_grid(name),
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=False,
    )
    search.fit(X, y)
    params = {k.removeprefix("classifier__"): v for k, v in search.best_params_.items()}
    final = build_pipeline(build_estimator(name, params, random_state))
    oof_probs = cross_val_predict(
        clone(final), X, y, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    threshold = tune_threshold(y, oof_probs, target_recall=target_recall)
    final.fit(X, y)
    return final, params, threshold


def threshold_metrics(y_true: pd.Series, probs: np.ndarray, threshold: float) -> dict[str, float]:
    """Metrics for probabilities thresholded at a fixed decision threshold."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "Recall": recall_score(y_true, preds, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "Precision": precision_score(y_true, preds, zero_division=0),
        "F2": fbeta_score(y_true, preds, beta=2, zero_division=0),
        "Accuracy": accuracy_score(y_true, preds),
        "ROC_AUC": roc_auc_score(y_true, probs),
        "FN": int(fn),
        "FP": int(fp),
    }


def nested_cv(
    X: pd.DataFrame,
    y: pd.Series,
    outer_folds: int = 5,
    inner_folds: int = 5,
    target_recall: float = DEFAULT_TARGET_RECALL,
    random_state: int = 42,
) -> pd.DataFrame:
    """Honest per-fold scores: each outer fold is scored by a model tuned without it."""
    outer = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=random_state)
    rows: list[dict[str, object]] = []
    for name in MODEL_NAMES:
        start = time.perf_counter()
        for fold, (tr, va) in enumerate(outer.split(X, y), start=1):
            model, params, threshold = tune_model(
                name, X.iloc[tr], y.iloc[tr], inner_folds, target_recall, random_state
            )
            probs = model.predict_proba(X.iloc[va])[:, 1]
            rows.append(
                {
                    "Model": name,
                    "Fold": fold,
                    "Threshold": threshold,
                    **threshold_metrics(y.iloc[va], probs, threshold),
                    "Params": json.dumps(params, default=str),
                }
            )
        print(f"  {name:<24} done in {time.perf_counter() - start:6.1f}s")
    return pd.DataFrame(rows)


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean and std of each metric per model, sorted by mean F2."""
    metrics = ["F2", "Recall", "Specificity", "Precision", "Accuracy", "ROC_AUC", "Threshold"]
    agg = folds.groupby("Model")[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["FN_total"] = folds.groupby("Model")["FN"].sum()
    agg["FP_total"] = folds.groupby("Model")["FP"].sum()
    return agg.sort_values("F2_mean", ascending=False).reset_index()


def _to_jsonable(params: dict[str, object]) -> dict[str, object]:
    """class_weight dict keys must be strings in JSON; convert back in load_selected_model."""
    out: dict[str, object] = {}
    for k, v in params.items():
        out[k] = {str(ck): cv for ck, cv in v.items()} if isinstance(v, dict) else v
    return out


def load_selected_model(path: str | Path = SELECTED_MODEL_PATH) -> dict[str, object]:
    """Load selected_model.json, restoring integer class_weight keys."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    config["params"] = {
        k: {int(ck): cv for ck, cv in v.items()} if isinstance(v, dict) else v
        for k, v in config["params"].items()
    }
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nested-CV model selection.")
    parser.add_argument("--input", default="heart.csv")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--target-recall", type=float, default=DEFAULT_TARGET_RECALL)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-dir", default="models")
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    args = parse_args()

    raw = load_data(args.input).drop_duplicates()
    X = raw.drop(columns=[TARGET_COLUMN])
    y = raw[TARGET_COLUMN]
    # Same split as save_model.py so the held-out test set is identical.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.random_state, stratify=y
    )
    print(
        f"Train: {len(X_train)} rows | Test (held out, used once at the end): {len(X_test)} rows"
    )

    print(f"\nNested CV ({args.outer_folds} outer x {args.inner_folds} inner folds):")
    folds = nested_cv(
        X_train, y_train, args.outer_folds, args.inner_folds, args.target_recall, args.random_state
    )
    summary = summarize(folds)

    with pd.option_context("display.width", 250, "display.max_columns", None):
        show = summary[
            ["Model", "F2_mean", "F2_std", "Recall_mean", "Specificity_mean",
             "Accuracy_mean", "ROC_AUC_mean", "ROC_AUC_std", "FN_total", "FP_total"]
        ]
        print("\n=== Nested CV summary (honest estimates, sorted by mean F2) ===")
        print(show.round(4).to_string(index=False))

    winner = str(summary.loc[0, "Model"])
    runner_up = str(summary.loc[1, "Model"])
    gap = summary.loc[0, "F2_mean"] - summary.loc[1, "F2_mean"]
    pooled_se = np.sqrt(
        (summary.loc[0, "F2_std"] ** 2 + summary.loc[1, "F2_std"] ** 2) / args.outer_folds
    )
    print(
        f"\nWinner: {winner} (F2 lead over {runner_up}: {gap:.4f}, "
        f"standard error of the difference ~{pooled_se:.4f}"
        f"{' -> within noise' if gap < pooled_se else ''})"
    )

    # Final tuning of the winner on the whole training set.
    final_model, params, threshold = tune_model(
        winner, X_train, y_train, args.inner_folds, args.target_recall, args.random_state
    )
    test_probs = final_model.predict_proba(X_test)[:, 1]
    test = threshold_metrics(y_test, test_probs, threshold)
    print(f"\nFinal {winner}: params={params}, threshold={threshold:.2f}")
    print("Held-out test set (reported only, not used for any decision):")
    print("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in test.items()))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out_dir / "nested_cv_folds.csv", index=False)
    summary.to_csv(out_dir / "nested_cv_summary.csv", index=False)
    winner_row = summary.loc[0]
    config = {
        "model": winner,
        "params": _to_jsonable(params),
        "threshold": threshold,
        "target_recall": args.target_recall,
        "selection_metric": "mean outer-fold F2 (nested CV on training set)",
        "nested_cv": {
            m: {"mean": float(winner_row[f"{m}_mean"]), "std": float(winner_row[f"{m}_std"])}
            for m in ["F2", "Recall", "Specificity", "Accuracy", "ROC_AUC"]
        },
        "test_set": {k: float(v) for k, v in test.items()},
        "random_state": args.random_state,
        "sklearn_version": sklearn.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    config_path = out_dir / "selected_model.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_dir / 'nested_cv_folds.csv'}, {out_dir / 'nested_cv_summary.csv'}, {config_path}")


if __name__ == "__main__":
    main()
