"""Fairness check: does the model work equally well for women/men and across ages?

Groups are small (only 6 sick women in the 184-patient test set), so the main
analysis uses all 918 patients with 5x5 repeated stratified CV: every patient
is scored 5 times by a copy of the deployed pipeline (same settings,
calibration and 0.20 threshold) that never saw them. Preprocessing and
calibration are refit inside every fold.

Per group it reports, averaged over the 5 passes, with Wilson 95% intervals
on one pass's counts:
  - recall (sick patients caught)    - the safety metric
  - specificity (healthy cleared)    - the false-alarm burden
  - calibration: mean predicted risk vs observed disease rate

Outputs:
  models/fairness_report.csv
  visualizations/fairness_by_group.png
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split  # noqa: E402

from confidence_intervals import wilson_interval  # noqa: E402
from data_preprocessing import TARGET_COLUMN, load_data  # noqa: E402
from model_selection import load_selected_model  # noqa: E402
from save_model import DEFAULT_MODEL_PATH, build_complete_pipeline, load_saved_pipeline  # noqa: E402

AGE_BINS = [0, 44, 54, 64, 120]
AGE_LABELS = ["<45", "45-54", "55-64", "65+"]


def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Sex group"] = out["Sex"].map({"F": "Women", "M": "Men"})
    out["Age group"] = pd.cut(out["Age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    return out


def repeated_oof(X: pd.DataFrame, y: pd.Series, n_repeats: int, seed: int) -> np.ndarray:
    """Out-of-fold probabilities of the deployed configuration, one row per repeat."""
    pipe = build_complete_pipeline(random_state=seed)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed)
    oof = np.zeros((n_repeats, len(y)))
    for i, (tr, va) in enumerate(rskf.split(X, y)):
        model = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        oof[i // 5, va] = model.predict_proba(X.iloc[va])[:, 1]
        print(f"  fold {i + 1}/{5 * n_repeats}", end="\r", flush=True)
    print()
    return oof


def group_metrics(y: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    pred = probs >= threshold
    pos, neg = y == 1, y == 0
    return {
        "Recall": pred[pos].mean() if pos.any() else np.nan,
        "Specificity": (~pred[neg]).mean() if neg.any() else np.nan,
        "Missed": int((~pred[pos]).sum()),
        "FalseAlarms": int(pred[neg].sum()),
        "MeanPredicted": probs.mean(),
        "Observed": y.mean(),
    }


def evaluate(groups: pd.DataFrame, y: pd.Series, oof: np.ndarray, threshold: float) -> pd.DataFrame:
    rows = []
    y_arr = y.to_numpy()
    for column in ["Sex group", "Age group"]:
        order = ["Women", "Men"] if column == "Sex group" else AGE_LABELS
        for name in ["All patients"] + order if column == "Sex group" else order:
            mask = np.ones(len(y_arr), bool) if name == "All patients" else (groups[column] == name).to_numpy()
            per_pass = pd.DataFrame([group_metrics(y_arr[mask], p[mask], threshold) for p in oof])
            n_sick, n_healthy = int(y_arr[mask].sum()), int((y_arr[mask] == 0).sum())
            mean = per_pass.mean()
            rec_lo, rec_hi = wilson_interval(round(mean["Recall"] * n_sick), n_sick)
            spe_lo, spe_hi = wilson_interval(round(mean["Specificity"] * n_healthy), n_healthy)
            rows.append({
                "Grouping": "Overall" if name == "All patients" else column.replace(" group", ""),
                "Group": name,
                "Patients": int(mask.sum()), "Sick": n_sick, "Healthy": n_healthy,
                "Recall": mean["Recall"], "Recall_Low": rec_lo, "Recall_High": rec_hi,
                "Specificity": mean["Specificity"], "Specificity_Low": spe_lo, "Specificity_High": spe_hi,
                "Missed_per_pass": mean["Missed"], "FalseAlarms_per_pass": mean["FalseAlarms"],
                "Mean_Predicted_Risk": mean["MeanPredicted"], "Observed_Disease_Rate": mean["Observed"],
            })
    return pd.DataFrame(rows).drop_duplicates(subset=["Grouping", "Group"])


def test_set_view(groups: pd.DataFrame, X: pd.DataFrame, y: pd.Series, seed: int, threshold: float) -> pd.DataFrame:
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    probs = load_saved_pipeline(DEFAULT_MODEL_PATH).predict_proba(X_te)[:, 1]
    g = groups.loc[X_te.index]
    rows = []
    for column in ["Sex group", "Age group"]:
        for name in sorted(g[column].unique()):
            mask = (g[column] == name).to_numpy()
            m = group_metrics(y_te.to_numpy()[mask], probs[mask], threshold)
            rows.append({"Group": name, "Sick": int(y_te.to_numpy()[mask].sum()), **m})
    return pd.DataFrame(rows)


def plot(report: pd.DataFrame, target: float, path: Path) -> None:
    sub = report[report["Group"] != "All patients"]
    labels = [f"{g}\n{s} / {h}" for g, s, h in zip(sub["Group"], sub["Sick"], sub["Healthy"])]
    x = np.arange(len(sub))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=130)
    for ax, metric, color, title in [
        (axes[0], "Recall", "#d1495b", "Sick patients caught (recall)"),
        (axes[1], "Specificity", "#2e86ab", "Healthy patients cleared (specificity)"),
    ]:
        vals = sub[metric].to_numpy()
        err = np.vstack([vals - sub[f"{metric}_Low"], sub[f"{metric}_High"] - vals])
        ax.bar(x, vals * 100, color=color, alpha=0.85)
        ax.errorbar(x, vals * 100, yerr=err * 100, fmt="none", ecolor="#333333", capsize=4, linewidth=1)
        overall = report.loc[report["Group"] == "All patients", metric].iloc[0]
        ax.axhline(overall * 100, color="#555555", linestyle="--", linewidth=1, label=f"All patients {overall:.1%}")
        if metric == "Recall":
            ax.axhline(target * 100, color="#d1495b", linestyle=":", linewidth=1, label=f"Target {target:.0%}")
        ax.axvline(1.5, color="#cccccc", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Group  (sick / healthy patients)", fontsize=8.5)
        ax.set_ylim(0 if metric == "Specificity" else 50, 100)
        ax.set_ylabel("%")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="lower left")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Fairness check: 5x5 repeated CV on all 918 patients (bars = 95% Wilson intervals)", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    parser = argparse.ArgumentParser(description="Fairness check by sex and age group.")
    parser.add_argument("--input", default="heart.csv")
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--plot", default="visualizations/fairness_by_group.png")
    parser.add_argument("--plot-only", action="store_true", help="Redraw the chart from fairness_report.csv.")
    args = parser.parse_args()

    if args.plot_only:
        report = pd.read_csv(Path(args.output_dir) / "fairness_report.csv")
        plot(report, float(load_selected_model()["target_recall"]), Path(args.plot))
        print(f"Redrew {args.plot}")
        return

    config = load_selected_model()
    seed, threshold = int(config.get("random_state", 42)), float(config["threshold"])
    raw = load_data(args.input).drop_duplicates()
    X, y = raw.drop(columns=[TARGET_COLUMN]), raw[TARGET_COLUMN]
    groups = add_groups(raw)

    print(f"Scoring {len(y)} patients x {args.n_repeats} passes with the deployed configuration...")
    oof = repeated_oof(X, y, args.n_repeats, seed)
    report = evaluate(groups, y, oof, threshold)
    show = report.copy()
    for c in ["Recall", "Recall_Low", "Recall_High", "Specificity", "Specificity_Low",
              "Specificity_High", "Mean_Predicted_Risk", "Observed_Disease_Rate"]:
        show[c] = (show[c] * 100).round(1)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print("\n=== Repeated CV on all patients (percent; missed / false alarms per pass) ===")
        print(show.round(1).to_string(index=False))
        print("\n=== Held-out test set (reported only; groups are tiny) ===")
        print(test_set_view(groups, X, y, seed, threshold).round(3).to_string(index=False))

    out = Path(args.output_dir)
    report.to_csv(out / "fairness_report.csv", index=False)
    plot(report, float(config["target_recall"]), Path(args.plot))
    print(f"\nSaved {out / 'fairness_report.csv'} and {args.plot}")


if __name__ == "__main__":
    main()
