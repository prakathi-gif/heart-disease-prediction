"""How certain are the reported results? Confidence intervals and threshold evidence.

Part A - held-out test set (184 patients): 95% confidence intervals for every
metric of the deployed pipeline, by bootstrap (2000 resamples) and, for the
proportions (recall, specificity, precision, accuracy), the Wilson interval.

Part B - decision threshold (training patients only, 5x5 repeated CV):
the recall the current threshold really delivers, and the threshold that
would be needed to reach the recall target. Reported, not applied.

Outputs:
  models/confidence_intervals.csv
  models/selected_model.json  (adds "test_set_ci" and "threshold_evidence")
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, fbeta_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from data_preprocessing import TARGET_COLUMN, load_data
from model_selection import (
    SELECTED_MODEL_PATH,
    build_pipeline,
    estimator_from_config,
    load_selected_model,
)
from save_model import DEFAULT_MODEL_PATH, load_saved_pipeline

Z_95 = 1.959964


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a proportion (well behaved near 0% and 100%)."""
    if total == 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def point_metrics(y: np.ndarray, pred: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Recall": tp / (tp + fn) if (tp + fn) else np.nan,
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "Precision": tp / (tp + fp) if (tp + fp) else np.nan,
        "Accuracy": (tp + tn) / len(y),
        "F2": fbeta_score(y, pred, beta=2, zero_division=0),
        "ROC_AUC": roc_auc_score(y, prob) if len(np.unique(y)) == 2 else np.nan,
    }


def bootstrap_intervals(
    y: np.ndarray, pred: np.ndarray, prob: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap: resample patients with replacement, recompute every metric."""
    rng = np.random.default_rng(seed)
    n = len(y)
    samples: dict[str, list[float]] = {}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        for k, v in point_metrics(y[idx], pred[idx], prob[idx]).items():
            samples.setdefault(k, []).append(v)
    return {
        k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
        for k, v in samples.items()
    }


def test_set_intervals(
    pipeline, X_test: pd.DataFrame, y_test: pd.Series, n_boot: int, seed: int
) -> pd.DataFrame:
    y = y_test.to_numpy()
    pred = pipeline.predict(X_test)
    prob = pipeline.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    point = point_metrics(y, pred, prob)
    boot = bootstrap_intervals(y, pred, prob, n_boot=n_boot, seed=seed)
    counts = {
        "Recall": (tp, tp + fn),
        "Specificity": (tn, tn + fp),
        "Precision": (tp, tp + fp),
        "Accuracy": (tp + tn, len(y)),
    }
    rows = []
    for metric, value in point.items():
        row = {
            "Metric": metric,
            "Value": float(value),
            "Bootstrap_Low": boot[metric][0],
            "Bootstrap_High": boot[metric][1],
        }
        if metric in counts:
            k, n = counts[metric]
            lo, hi = wilson_interval(int(k), int(n))
            row.update({"Count": f"{int(k)}/{int(n)}", "Wilson_Low": lo, "Wilson_High": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def threshold_evidence(
    config: dict, X_train: pd.DataFrame, y_train: pd.Series, n_repeats: int = 5, seed: int = 42
) -> dict[str, object]:
    """Out-of-fold probabilities on the training set, repeated with different shuffles."""
    target = float(config["target_recall"])
    threshold = float(config["threshold"])
    base = build_pipeline(estimator_from_config(config, seed))
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed)
    oof = np.zeros((n_repeats, len(y_train)))
    for i, (tr, va) in enumerate(rskf.split(X_train, y_train)):
        model = clone(base).fit(X_train.iloc[tr], y_train.iloc[tr])
        oof[i // 5, va] = model.predict_proba(X_train.iloc[va])[:, 1]

    y = y_train.to_numpy()
    pos = y == 1
    recall_at_current, needed_threshold, spec_at_needed = [], [], []
    candidates = np.round(np.arange(0.05, 0.91, 0.01), 2)
    for probs in oof:
        recall_at_current.append(float((probs[pos] >= threshold).mean()))
        meeting = [t for t in candidates if (probs[pos] >= t).mean() >= target]
        t_needed = float(max(meeting)) if meeting else float(candidates[0])
        needed_threshold.append(t_needed)
        spec_at_needed.append(float((probs[~pos] < t_needed).mean()))

    pooled_tp = int(sum((p[pos] >= threshold).sum() for p in oof))
    pooled_n = int(pos.sum() * n_repeats)
    return {
        "current_threshold": threshold,
        "target_recall": target,
        "recall_at_current_per_repeat": recall_at_current,
        "recall_at_current_mean": float(np.mean(recall_at_current)),
        "recall_at_current_wilson_95": list(wilson_interval(pooled_tp // n_repeats, pooled_n // n_repeats)),
        "threshold_for_target_per_repeat": needed_threshold,
        "threshold_for_target_median": float(np.median(needed_threshold)),
        "specificity_at_that_threshold_mean": float(np.mean(spec_at_needed)),
        "note": "Training patients only (5x5 repeated CV). Reported, not applied: the threshold is re-chosen after the calibration step.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Confidence intervals and threshold evidence.")
    parser.add_argument("--input", default="heart.csv")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--config", default=str(SELECTED_MODEL_PATH))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--output-dir", default="models")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_selected_model(args.config)
    seed = int(config.get("random_state", 42))
    raw = load_data(args.input).drop_duplicates()
    X, y = raw.drop(columns=[TARGET_COLUMN]), raw[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    pipeline = load_saved_pipeline(args.model_path)
    ci = test_set_intervals(pipeline, X_test, y_test, args.n_boot, seed)
    with pd.option_context("display.width", 200):
        print("=== Part A: held-out test set, 95% confidence intervals ===")
        print(ci.round(4).to_string(index=False))

    evidence = threshold_evidence(config, X_train, y_train, seed=seed)
    print("\n=== Part B: decision threshold evidence (training patients, 5x5 repeated CV) ===")
    print(f"Recall at current threshold {evidence['current_threshold']:.2f}: "
          f"{evidence['recall_at_current_mean']:.4f} per repeat {np.round(evidence['recall_at_current_per_repeat'], 4).tolist()}")
    print(f"Highest threshold that still reaches {evidence['target_recall']:.0%} recall: median "
          f"{evidence['threshold_for_target_median']:.2f}, per repeat {evidence['threshold_for_target_per_repeat']}")
    print(f"Specificity at that highest threshold: {evidence['specificity_at_that_threshold_mean']:.4f}"
          " (the deployed threshold may sit lower, as a safety margin)")

    out_dir = Path(args.output_dir)
    ci.to_csv(out_dir / "confidence_intervals.csv", index=False)
    path = Path(args.config)
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["test_set_ci"] = {
        r["Metric"]: {
            "low": float(r["Wilson_Low"] if pd.notna(r.get("Wilson_Low")) else r["Bootstrap_Low"]),
            "high": float(r["Wilson_High"] if pd.notna(r.get("Wilson_High")) else r["Bootstrap_High"]),
            "method": "wilson" if pd.notna(r.get("Wilson_Low")) else "bootstrap",
        }
        for r in ci.to_dict("records")
    }
    stored["threshold_evidence"] = evidence
    path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'confidence_intervals.csv'} and updated {path}")


if __name__ == "__main__":
    main()
