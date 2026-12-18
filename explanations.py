"""Per-patient explanations: exact Shapley values (SHAP) for the deployed pipeline.

Why not the `shap` library: the deployed model is a full pipeline (zero
cleaning -> KNN imputation -> encoding -> five sigmoid-calibrated random
forests averaged). Tree explainers only see one raw forest, not the calibrated
probability the apps show. With 11 inputs there are just 2**11 = 2048 input
combinations, so the Shapley values can be computed EXACTLY, model-agnostic,
on the very number shown to the user, with no extra dependency.

What the numbers mean (baseline Shapley, reference = HEALTHY_REFERENCE):
  reference risk + sum(contributions) == patient's predicted risk   (exactly)
Each contribution is that input's fair share of the difference between the
patient and a healthy reference person, averaged over every order in which
the inputs could be switched from reference to patient values, so
interactions (e.g. age together with ST slope) are shared fairly.
"""

from __future__ import annotations

from math import factorial

import numpy as np
import pandas as pd

FEATURES = [
    "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
    "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope",
]

# A healthy reference person: every input at a typical low-risk value.
HEALTHY_REFERENCE: dict[str, int | float | str] = {
    "Age": 45, "Sex": "F", "ChestPainType": "ATA", "RestingBP": 120,
    "Cholesterol": 210, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 165,
    "ExerciseAngina": "N", "Oldpeak": 0.0, "ST_Slope": "Up",
}

_N = len(FEATURES)
_MASKS = np.arange(2**_N)
# bit j of a mask set -> feature j takes the patient's value
_IN_MASK = ((_MASKS[:, None] >> np.arange(_N)) & 1).astype(bool)
_SIZES = _IN_MASK.sum(axis=1)
_WEIGHTS = np.array(
    [factorial(s) * factorial(_N - s - 1) / factorial(_N) for s in range(_N)]
)


def _coalition_frame(patient: dict, reference: dict) -> pd.DataFrame:
    """All 2048 rows mixing patient and reference values."""
    columns = {}
    for j, name in enumerate(FEATURES):
        columns[name] = np.where(_IN_MASK[:, j], patient[name], reference[name])
    frame = pd.DataFrame(columns, columns=FEATURES)
    # np.where turns mixed types into strings/objects; restore numeric columns.
    for name in FEATURES:
        if isinstance(reference[name], (int, float)) and not isinstance(reference[name], bool):
            frame[name] = pd.to_numeric(frame[name])
    return frame


def shapley_values(
    pipeline, patient: dict, reference: dict | None = None
) -> tuple[dict[str, float], float, float]:
    """Exact Shapley contributions (probability units) for one patient.

    Returns (contributions, reference_risk, patient_risk), where
    reference_risk + sum(contributions.values()) == patient_risk.
    """
    reference = reference or HEALTHY_REFERENCE
    values = pipeline.predict_proba(_coalition_frame(patient, reference))[:, 1]
    contributions = {}
    for j, name in enumerate(FEATURES):
        without = ~_IN_MASK[:, j]
        masks = _MASKS[without]
        gain = values[masks | (1 << j)] - values[masks]
        contributions[name] = float(np.sum(_WEIGHTS[_SIZES[masks]] * gain))
    return contributions, float(values[0]), float(values[-1])


def shapley_table(pipeline, patients: pd.DataFrame, reference: dict | None = None) -> pd.DataFrame:
    """Shapley contributions for many patients (one row each), plus reference/patient risk."""
    rows = []
    for record in patients[FEATURES].to_dict("records"):
        contributions, ref_risk, risk = shapley_values(pipeline, record, reference)
        rows.append({**contributions, "reference_risk": ref_risk, "risk": risk})
    return pd.DataFrame(rows, index=patients.index)
