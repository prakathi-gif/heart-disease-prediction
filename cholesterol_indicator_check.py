"""Should the model get a "cholesterol was missing" indicator? Evidence says no.

172 of 918 patients have Cholesterol = 0 (not recorded). This script checks
whether adding a 0/1 "missing" column helps, and why. Run:

    python cholesterol_indicator_check.py

Findings (2026-12-18, Random Forest from models/selected_model.json):
  - All 172 missing values sit in one contiguous block of rows (293-536), i.e.
    one or two of the five source hospitals never recorded cholesterol.
  - Those patients have heart disease 88% of the time vs 48% for the rest.
  - The indicator raises ROC-AUC only through those patients (+0.004 overall,
    +0.0004 for patients whose cholesterol was measured): it learns WHICH
    HOSPITAL a patient came from, not anything medical (shortcut learning).
  - In the apps, 0 means "unknown". With the indicator, leaving cholesterol
    blank raises one test patient's risk from 25% to 37% - over the alert
    threshold - purely for not knowing the value.
Decision: no indicator. Missing cholesterol stays KNN-imputed, which barely
moves the risk (24.2% -> 25.0% for the same patient).

Project files are not modified.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from data_preprocessing import TARGET_COLUMN, load_data
from model_selection import build_estimator, build_pipeline, load_selected_model


def pipeline_without(cfg: dict) -> Pipeline:
    return build_pipeline(build_estimator(cfg["model"], cfg["params"]))


def pipeline_with_indicator(cfg: dict) -> Pipeline:
    base = pipeline_without(cfg)
    pre = base.named_steps["preprocessor"]
    pre.set_output(transform="default")
    features = FeatureUnion(
        [
            ("pre", pre),
            ("miss", ColumnTransformer([("m", MissingIndicator(features="all"), ["Cholesterol"])])),
        ]
    )
    return Pipeline(
        [
            ("zero_cleaner", base.named_steps["zero_cleaner"]),
            ("features", features),
            ("classifier", base.named_steps["classifier"]),
        ]
    )


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    cfg = load_selected_model()
    raw = load_data("heart.csv").drop_duplicates()

    missing = raw["Cholesterol"].eq(0)
    print("=== Who has missing cholesterol? ===")
    print(
        raw.assign(missing=missing)
        .groupby("missing")
        .agg(patients=("HeartDisease", "size"), disease_rate=("HeartDisease", "mean"),
             mean_age=("Age", "mean"), mean_maxhr=("MaxHR", "mean"))
        .round(3)
        .to_string()
    )
    print(f"Missing rows span positions {raw.index[missing].min()}-{raw.index[missing].max()} "
          "(one contiguous block -> source-hospital artifact)\n")

    X, y = raw.drop(columns=[TARGET_COLUMN]), raw[TARGET_COLUMN]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    measured_tr = ~X_tr["Cholesterol"].eq(0).to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

    print("=== 5x5 repeated CV on training patients ===")
    fitted = {}
    for name, make in [("without indicator", pipeline_without), ("with indicator", pipeline_with_indicator)]:
        all_auc, measured_auc = [], []
        for tr, va in rskf.split(X_tr, y_tr):
            model = clone(make(cfg)).fit(X_tr.iloc[tr], y_tr.iloc[tr])
            p = model.predict_proba(X_tr.iloc[va])[:, 1]
            all_auc.append(roc_auc_score(y_tr.iloc[va], p))
            keep = measured_tr[va]
            measured_auc.append(roc_auc_score(y_tr.iloc[va][keep], p[keep]))
        fitted[name] = make(cfg).fit(X_tr, y_tr)
        print(f"{name:18s} ROC-AUC all patients {np.mean(all_auc):.4f} | "
              f"cholesterol measured only {np.mean(measured_auc):.4f}")

    print("\n=== Same patient: cholesterol recorded vs left blank (0 = unknown) ===")
    patient = X_te[X_te["Cholesterol"] > 0].iloc[[0]].copy()
    blank = patient.copy()
    blank["Cholesterol"] = 0
    for name, model in fitted.items():
        before = model.predict_proba(patient)[0, 1]
        after = model.predict_proba(blank)[0, 1]
        print(f"{name:18s} risk {before:.1%} -> {after:.1%} (threshold {cfg['threshold']:.0%})")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
