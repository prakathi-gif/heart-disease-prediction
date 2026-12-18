"""Model-wide SHAP analysis of the deployed pipeline on the held-out test patients.

Uses the exact Shapley values from explanations.py (the same numbers the apps
show per patient) for all 184 test patients, then summarises:
  - mean |SHAP|: how many risk points an input moves a typical patient
  - mean SHAP among patients with / without heart disease

Outputs:
  models/shap_values_test.csv        one row per test patient
  models/shap_importance.csv         per-input summary (used by the apps)
  visualizations/shap_summary.png    importance bars + per-patient spread
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from data_preprocessing import TARGET_COLUMN, load_data  # noqa: E402
from explanations import FEATURES, HEALTHY_REFERENCE, shapley_table  # noqa: E402
from save_model import DEFAULT_MODEL_PATH, load_saved_pipeline  # noqa: E402

LABELS = {
    "ST_Slope": "ST slope", "ChestPainType": "Chest pain type", "Oldpeak": "ST depression (Oldpeak)",
    "MaxHR": "Max heart rate", "ExerciseAngina": "Exercise angina", "Sex": "Sex",
    "FastingBS": "Fasting blood sugar", "Age": "Age", "Cholesterol": "Cholesterol",
    "RestingECG": "Resting ECG", "RestingBP": "Resting blood pressure",
}


def summarise(shap_df: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    rows = []
    for f in FEATURES:
        v = shap_df[f]
        rows.append({
            "Feature": f,
            "Mean_Abs_SHAP": float(v.abs().mean()),
            "Mean_SHAP_Disease": float(v[y == 1].mean()),
            "Mean_SHAP_No_Disease": float(v[y == 0].mean()),
            "Share_Raising_Risk": float((v > 0.005).mean()),
        })
    return pd.DataFrame(rows).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)


def plot_summary(shap_df: pd.DataFrame, y: pd.Series, summary: pd.DataFrame, ref_risk: float, path: Path) -> None:
    order = list(summary["Feature"])[::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.4), dpi=130, gridspec_kw={"width_ratios": [1, 1.5]})
    ax1.barh([LABELS[f] for f in order], summary.set_index("Feature").loc[order, "Mean_Abs_SHAP"] * 100,
             color="#2e86ab")
    ax1.set_xlabel("Average risk points moved (mean |SHAP|)")
    ax1.set_title("Which inputs matter most", fontsize=10)
    ax1.grid(axis="x", alpha=0.25)

    rng = np.random.default_rng(0)
    for i, f in enumerate(order):
        for label, color in [(0, "#3b8b5a"), (1, "#d1495b")]:
            vals = shap_df.loc[y == label, f] * 100
            jitter = rng.uniform(-0.18, 0.18, len(vals)) + (0.12 if label else -0.12)
            ax2.scatter(vals, np.full(len(vals), i) + jitter, s=7, alpha=0.55, color=color,
                        label=("Has heart disease" if label else "No heart disease") if i == 0 else None)
    ax2.axvline(0, color="#9aa5ab", linewidth=1)
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([LABELS[f] for f in order])
    ax2.set_xlabel("Risk points added for each patient (SHAP)")
    ax2.set_title(f"Per patient: points above a healthy reference ({ref_risk:.1%})", fontsize=10)
    ax2.legend(loc="lower right", fontsize=8, frameon=False)
    ax2.grid(axis="x", alpha=0.25)
    fig.suptitle("SHAP explanation of the deployed model (184 held-out test patients)", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    parser = argparse.ArgumentParser(description="Model-wide SHAP analysis on the test set.")
    parser.add_argument("--input", default="heart.csv")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--plot", default="visualizations/shap_summary.png")
    args = parser.parse_args()

    raw = load_data(args.input).drop_duplicates()
    X, y = raw.drop(columns=[TARGET_COLUMN]), raw[TARGET_COLUMN]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipeline = load_saved_pipeline(args.model_path)

    start = time.perf_counter()
    shap_df = shapley_table(pipeline, X_test, HEALTHY_REFERENCE)
    print(f"Exact SHAP for {len(shap_df)} test patients in {time.perf_counter() - start:.0f}s")
    gap = (shap_df["reference_risk"] + shap_df[FEATURES].sum(axis=1) - shap_df["risk"]).abs().max()
    print(f"Additivity check (reference + contributions - risk), max error: {gap:.2e}")

    summary = summarise(shap_df, y_test)
    with pd.option_context("display.width", 200):
        print((summary.set_index("Feature") * [100, 100, 100, 1]).round(2).to_string())

    out = Path(args.output_dir)
    shap_df.assign(HeartDisease=y_test).to_csv(out / "shap_values_test.csv", index=False)
    summary.to_csv(out / "shap_importance.csv", index=False)
    plot_summary(shap_df, y_test, summary, float(shap_df["reference_risk"].iloc[0]), Path(args.plot))
    print(f"Saved {out / 'shap_values_test.csv'}, {out / 'shap_importance.csv'}, {args.plot}")


if __name__ == "__main__":
    main()
