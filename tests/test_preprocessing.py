"""Preprocessing: zero handling, encoding, no leakage-prone surprises."""

import numpy as np
import pandas as pd

from data_preprocessing import (
    NOMINAL_CATEGORIES,
    build_preprocessor,
    load_data,
    replace_invalid_zeros,
)


def raw_features() -> pd.DataFrame:
    return load_data("heart.csv").drop(columns=["HeartDisease"])


def test_invalid_zeros_become_missing():
    df = pd.DataFrame({"RestingBP": [0, 120], "Cholesterol": [0, 200], "Oldpeak": [0.0, 1.0]})
    cleaned = replace_invalid_zeros(df)
    assert cleaned["RestingBP"].isna().tolist() == [True, False]
    assert cleaned["Cholesterol"].isna().tolist() == [True, False]
    assert cleaned["Oldpeak"].tolist() == [0.0, 1.0], "Oldpeak 0 is a valid value"
    assert df["Cholesterol"].tolist() == [0, 200], "input must not be modified in place"


def test_preprocessor_outputs_16_columns_without_missing_values():
    X = replace_invalid_zeros(raw_features())
    out = build_preprocessor().fit_transform(X)
    assert out.shape == (len(X), 16)
    assert not out.isna().any().any()


def test_nominal_features_are_one_hot_not_ordered():
    X = replace_invalid_zeros(raw_features())
    out = build_preprocessor().fit_transform(X)
    for feature, categories in NOMINAL_CATEGORIES.items():
        cols = [f"{feature}_{c}" for c in categories]
        assert set(cols) <= set(out.columns)
        assert "ChestPainType" not in out.columns and "RestingECG" not in out.columns
        np.testing.assert_array_equal(out[cols].sum(axis=1), 1)  # exactly one category per row


def test_unknown_category_does_not_crash():
    X = replace_invalid_zeros(raw_features())
    pre = build_preprocessor().fit(X)
    odd = X.head(1).copy()
    odd["ChestPainType"] = "UNKNOWN"
    out = pre.transform(odd)
    assert out.filter(like="ChestPainType_").sum(axis=1).iloc[0] == 0
