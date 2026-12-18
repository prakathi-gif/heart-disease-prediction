"""SHAP explanations add up exactly and behave like Shapley values."""

import pandas as pd
import pytest

from conftest import HIGH_RISK, LOW_RISK
from explanations import FEATURES, HEALTHY_REFERENCE, shapley_values


@pytest.mark.parametrize("patient", [HIGH_RISK, LOW_RISK], ids=["high", "low"])
def test_contributions_add_up_to_risk(pipeline, patient):
    contributions, reference_risk, risk = shapley_values(pipeline, patient)
    direct = pipeline.predict_proba(pd.DataFrame([patient]))[0, 1]
    assert set(contributions) == set(FEATURES)
    assert risk == pytest.approx(direct, abs=1e-12)
    assert reference_risk + sum(contributions.values()) == pytest.approx(risk, abs=1e-9)


def test_reference_patient_has_zero_contributions(pipeline):
    contributions, _, _ = shapley_values(pipeline, dict(HEALTHY_REFERENCE))
    assert max(abs(v) for v in contributions.values()) < 1e-12


def test_unchanged_input_contributes_nothing(pipeline):
    """An input equal to the reference value gets exactly zero (Shapley 'dummy' property)."""
    patient = dict(HIGH_RISK, Age=HEALTHY_REFERENCE["Age"])
    contributions, _, _ = shapley_values(pipeline, patient)
    assert abs(contributions["Age"]) < 1e-12


def test_high_risk_drivers_are_clinically_sensible(pipeline):
    contributions, _, _ = shapley_values(pipeline, HIGH_RISK)
    top_two = sorted(contributions, key=lambda k: -contributions[k])[:2]
    assert set(top_two) == {"ST_Slope", "ChestPainType"}
