"""Are the risk percentages trustworthy? Calibration check, fix, and threshold re-choice.

A model is calibrated when, among patients it gives "30% risk", about 30%
really have heart disease. The apps show these percentages to users, so they
must mean what they say.

Everything below is decided on the 734 training patients only:
  1. 5x5 repeated CV out-of-fold probabilities for three variants of the
     selected model: uncalibrated, sigmoid-calibrated, isotonic-calibrated
     (CalibratedClassifierCV, 5 internal folds).
  2. Compare Brier score (mean squared error of the probabilities), log loss
     and expected calibration error (ECE). Pick the lowest Brier score; keep
     the simpler variant unless the gain is larger than 0.001.
  3. Re-choose the decision threshold for the chosen variant: tune it on each
     of the 5 repeats' out-of-fold probabilities (>= target recall, best F2)
     and take the median, which is steadier than a single run.
The held-out test set is then used once, only to report.

Outputs:
  models/calibration_report.csv              metrics per variant
  visualizations/calibration_curve.png       reliability diagram
  models/selected_model.json                 "calibration", "threshold",
                                             "calibration_report" updated
Then run save_model.py, confidence_intervals.py and cross_validation.py.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split  # noqa: E402

from data_preprocessing import TARGET_COLUMN, load_data  # noqa: E402
from model_selection import (  # noqa: E402
    SELECTED_MODEL_PATH,
    build_pipeline,
    estimator_from_config,
    load_selected_model,
    tune_threshold,
)

VARIANTS = [None, "sigmoid", "isotonic"]
LABELS = {None: "Uncalibrated", "sigmoid": "Sigmoid (Platt)", "isotonic": "Isotonic"}
MIN_GAIN = 0.001  # Brier improvement needed to prefer a more complex variant


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Average gap between predicted and observed risk, weighted by bin size."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def oof_probabilities(
    config: dict, method: str | None, X: pd.DataFrame, y: pd.Series, n_repeats: int, seed: int
) -> np.ndarray:
    """Out-of-fold probabilities, one row per repeat."""
    cfg = {**config, "calibration": method}
    base = build_pipeline(estimator_from_config(cfg, seed))
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed)
    oof = np.zeros((n_repeats, len(y)))
    for i, (tr, va) in enumerate(rskf.split(X, y)):
        model = clone(base).fit(X.iloc[tr], y.iloc[tr])
        oof[i // 5, va] = model.predict_proba(X.iloc[va])[:, 1]
    return oof


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "Brier": brier_score_loss(y, p),
        "LogLoss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "ECE": expected_calibration_error(y, p),
        "ROC_AUC": roc_auc_score(y, p),
    }


def plot_reliability(curves: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.6), dpi=130)
    ax.plot([0, 1], [0, 1], color="#9aa5ab", linestyle="--", linewidth=1, label="Perfect calibration")
    styles = {
        "Uncalibrated": ("#d1495b", "o"),
        "Sigmoid (Platt)": ("#2e86ab", "s"),
        "Isotonic": ("#3b8b5a", "^"),
    }
    for label, (mean_pred, frac_pos) in curves.items():
        color, marker = styles.get(label.split(" [")[0], ("#555555", "o"))
        ax.plot(mean_pred, frac_pos, marker=marker, color=color, linewidth=1.8, markersize=5, label=label)
    ax.set_xlabel("Predicted risk (model output)")
    ax.set_ylabel("Observed share with heart disease")
    ax.set_title("Calibration: does predicted risk match reality?\n(out-of-fold, 734 training patients, 5x5 repeated CV)", fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibration check and threshold re-choice.")
    parser.add_argument("--input", default="heart.csv")
    parser.add_argument("--config", default=str(SELECTED_MODEL_PATH))
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--plot", default="visualizations/calibration_curve.png")
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    args = parse_args()
    config = load_selected_model(args.config)
    seed = int(config.get("random_state", 42))
    target = float(config["target_recall"])
    raw = load_data(args.input).drop_duplicates()
    X, y = raw.drop(columns=[TARGET_COLUMN]), raw[TARGET_COLUMN]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    y_arr = y_tr.to_numpy()

    rows, oofs, curves = [], {}, {}
    for method in VARIANTS:
        oof = oof_probabilities(config, method, X_tr, y_tr, args.n_repeats, seed)
        oofs[method] = oof
        per_repeat = pd.DataFrame([score(y_arr, p) for p in oof])
        row = {"Variant": LABELS[method], "Method": method or "none"}
        for m in per_repeat.columns:
            row[f"{m}_mean"] = per_repeat[m].mean()
            row[f"{m}_std"] = per_repeat[m].std()
        rows.append(row)
        pooled_p = oof.ravel()
        pooled_y = np.tile(y_arr, args.n_repeats)
        curves[f"{LABELS[method]} [ECE {row['ECE_mean']:.3f}]"] = calibration_curve(
            pooled_y, pooled_p, n_bins=10, strategy="uniform"
        )[::-1]
    report = pd.DataFrame(rows)

    # Choose: lowest Brier, but a more complex variant must beat simpler ones by MIN_GAIN.
    chosen_idx = 0
    for i in range(1, len(report)):
        if report.loc[i, "Brier_mean"] < report.loc[chosen_idx, "Brier_mean"] - MIN_GAIN:
            chosen_idx = i
    chosen = VARIANTS[chosen_idx]

    thresholds = [tune_threshold(y_tr, p, target_recall=target) for p in oofs[chosen]]
    new_threshold = float(np.median(thresholds))
    pos = y_arr == 1
    recall_new = float(np.mean([(p[pos] >= new_threshold).mean() for p in oofs[chosen]]))
    spec_new = float(np.mean([(p[~pos] < new_threshold).mean() for p in oofs[chosen]]))

    # Held-out test set: report only.
    test_rows = []
    for method in VARIANTS:
        cfg = {**config, "calibration": method}
        model = build_pipeline(estimator_from_config(cfg, seed)).fit(X_tr, y_tr)
        p = model.predict_proba(X_te)[:, 1]
        test_rows.append({"Variant": LABELS[method], **{f"Test_{k}": v for k, v in score(y_te.to_numpy(), p).items()}})
    report = report.merge(pd.DataFrame(test_rows), on="Variant")

    with pd.option_context("display.width", 220, "display.max_columns", None):
        print("=== Calibration on training patients (5x5 repeated CV, out-of-fold) + test (reported only) ===")
        cols = ["Variant", "Brier_mean", "Brier_std", "LogLoss_mean", "ECE_mean", "ROC_AUC_mean",
                "Test_Brier", "Test_ECE", "Test_ROC_AUC"]
        print(report[cols].round(4).to_string(index=False))
    print(f"\nChosen: {LABELS[chosen]} (lowest Brier; simpler variant kept unless > {MIN_GAIN} better)")
    print(f"Threshold for >= {target:.0%} recall: per repeat {thresholds} -> median {new_threshold:.2f}")
    print(f"  training CV at {new_threshold:.2f}: recall {recall_new:.4f}, specificity {spec_new:.4f}")

    out_dir = Path(args.output_dir)
    report.to_csv(out_dir / "calibration_report.csv", index=False)
    plot_reliability(curves, Path(args.plot))

    path = Path(args.config)
    stored = json.loads(path.read_text(encoding="utf-8"))
    old_threshold = stored["threshold"]
    stored["calibration"] = chosen
    stored["threshold"] = new_threshold
    stored["threshold_method"] = (
        f"median of {args.n_repeats} repeated-CV tuned thresholds (>= {target:.0%} recall, best F2), "
        "on calibrated out-of-fold probabilities"
    )
    stored["calibration_report"] = {
        "chosen": chosen or "none",
        "previous_threshold": old_threshold,
        "thresholds_per_repeat": thresholds,
        "cv_recall_at_threshold": recall_new,
        "cv_specificity_at_threshold": spec_new,
        "variants": report.round(5).to_dict("records"),
    }
    stored.pop("threshold_evidence", None)  # superseded; confidence_intervals.py recomputes it
    path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'calibration_report.csv'}, {args.plot}; updated {path}")
    print("Next: python save_model.py && python confidence_intervals.py && python cross_validation.py")


if __name__ == "__main__":
    main()
