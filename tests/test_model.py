"""The saved model and its config agree, and its behaviour is sane."""

import pandas as pd
import pytest
import sklearn

from confidence_intervals import wilson_interval
from conftest import HIGH_RISK, LOW_RISK
from data_preprocessing import load_data
from model_selection import tune_threshold


def test_config_matches_saved_pipeline(pipeline, config):
    clf = pipeline.named_steps["classifier"]
    assert clf.threshold == pytest.approx(config["threshold"])
    assert config["model"] == "Random Forest"
    assert config["sklearn_version"] == sklearn.__version__, "model must be loaded with the version that built it"


def test_predict_equals_threshold_rule(pipeline, config):
    """The apps compute yes/no as risk >= threshold; it must match pipeline.predict."""
    X = load_data("heart.csv").drop(columns=["HeartDisease"])
    probs = pipeline.predict_proba(X)[:, 1]
    assert ((probs >= config["threshold"]).astype(int) == pipeline.predict(X)).all()


def test_high_and_low_risk_patients(pipeline, config):
    probs = pipeline.predict_proba(pd.DataFrame([HIGH_RISK, LOW_RISK]))[:, 1]
    assert probs[0] > 0.8 > config["threshold"] > probs[1]


def test_missing_cholesterol_is_handled(pipeline):
    patient = dict(LOW_RISK, Cholesterol=0, RestingBP=0)
    prob = pipeline.predict_proba(pd.DataFrame([patient]))[0, 1]
    assert 0.0 <= prob <= 1.0


def test_recorded_test_results_meet_safety_floor(config):
    test = config["test_set"]
    assert test["Recall"] >= 0.90, "deployed model catches at least 90% of sick test patients"
    assert test["TP"] + test["FN"] == test["n_positive"] == 102


def test_tune_threshold_meets_recall_target():
    y = pd.Series([1] * 50 + [0] * 50)
    probs = pd.Series([0.9] * 45 + [0.3] * 5 + [0.2] * 50).to_numpy()
    t = tune_threshold(y, probs, target_recall=0.97)
    assert ((probs >= t)[:50]).mean() >= 0.97


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(97, 102)
    assert lo == pytest.approx(0.8903, abs=1e-3) and hi == pytest.approx(0.9789, abs=1e-3)
    assert wilson_interval(0, 10)[0] == pytest.approx(0.0, abs=1e-12)
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0, abs=1e-12)
