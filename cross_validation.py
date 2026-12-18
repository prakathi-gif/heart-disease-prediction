"""Stability check for the selected model across many train/validation splits.

Model choice happens in model_selection.py (nested CV). This script answers a
different question: once chosen, how much do the deployed settings' scores move
from one split to the next? It refits the exact pipeline from
models/selected_model.json in 5-fold, 10-fold and 5x5 repeated stratified CV on
the full cleaned dataset, with preprocessing fitted inside every fold.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from data_preprocessing import TARGET_COLUMN, load_data
from model_selection import SELECTED_MODEL_PATH, load_selected_model
from save_model import build_complete_pipeline


def load_clean_full_dataset(
    filepath: str | Path = "heart.csv",
) -> tuple[pd.DataFrame, pd.Series]:
    """Raw rows minus duplicates; zero-cleaning and preprocessing live in the pipeline."""
    df = load_data(filepath).drop_duplicates()
    return df.drop(columns=[TARGET_COLUMN]), df[TARGET_COLUMN]


def evaluate_splits(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    splitter: StratifiedKFold | RepeatedStratifiedKFold,
) -> pd.DataFrame:
    """Fit a fresh copy of the pipeline on each training split and score its validation split."""
    rows: list[dict[str, float | int]] = []
    for split, (tr, va) in enumerate(splitter.split(X, y), start=1):
        model = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        y_va = y.iloc[va]
        preds = model.predict(X.iloc[va])
        probs = model.predict_proba(X.iloc[va])[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_va, preds, labels=[0, 1]).ravel()
        rows.append(
            {
                "Split": split,
                "Accuracy": accuracy_score(y_va, preds),
                "Precision": precision_score(y_va, preds, zero_division=0),
                "Recall": recall_score(y_va, preds, zero_division=0),
                "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
                "F2-score": fbeta_score(y_va, preds, beta=2, zero_division=0),
                "ROC-AUC": roc_auc_score(y_va, probs),
                "FN": int(fn),
                "FP": int(fp),
            }
        )
    return pd.DataFrame(rows)


def summary_line(name: str, df: pd.DataFrame, n_positive: int) -> str:
    parts = [
        f"{m}: {df[m].mean():.4f} +/- {df[m].std():.4f}"
        for m in ["Accuracy", "Recall", "Specificity", "F2-score", "ROC-AUC"]
    ]
    return f"{name} mean +/- std -> " + ", ".join(parts) + f", missed patients per full pass: {df['FN'].sum():.1f}/{n_positive}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stability check of the selected model across CV splits."
    )
    parser.add_argument("--input", default="heart.csv", help="Raw CSV dataset.")
    parser.add_argument(
        "--config", default=str(SELECTED_MODEL_PATH), help="selected_model.json path."
    )
    parser.add_argument("--output-dir", default="models", help="Where to save CSVs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_selected_model(args.config)
    X, y = load_clean_full_dataset(args.input)
    pipe = build_complete_pipeline(config_path=args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Selected model: {config['model']} | params={config['params']} | threshold={config['threshold']:.2f}")
    runs = {
        "5-fold": StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        "10-fold": StratifiedKFold(n_splits=10, shuffle=True, random_state=42),
        "5x5 repeated": RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42),
    }
    files = {"5-fold": "cv_selected_5fold.csv", "10-fold": "cv_selected_10fold.csv",
             "5x5 repeated": "cv_selected_repeated_5x5.csv"}
    n_pos = int(y.sum())
    for name, splitter in runs.items():
        df = evaluate_splits(pipe, X, y, splitter)
        df.to_csv(out_dir / files[name], index=False)
        repeats = getattr(splitter, "n_repeats", 1)
        df_line = df.copy()
        df_line["FN"] = df["FN"] / repeats  # FN per full pass over the data
        print(summary_line(name, df_line, n_pos))
    print(f"\nSaved {', '.join(files.values())} to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
