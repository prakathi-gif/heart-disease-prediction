"""Flask API: predictions, validation, explanations, bulk upload, history, model info."""

import io

import pytest

from conftest import HIGH_RISK, LOW_RISK


def test_health_reports_threshold(client, config):
    body = client.get("/api/health").get_json()
    assert body["status"] == "ok"
    assert body["threshold"] == pytest.approx(config["threshold"])


def test_predict_high_risk_with_explanation(client):
    body = client.post("/api/predict", json={**HIGH_RISK, "save": False}).get_json()
    assert body["prediction"] == 1 and body["band"] == "High risk"
    assert body["imputed"] == ["Cholesterol"]
    total = body["reference_percent"] + sum(f["impact"] for f in body["factors"])
    assert total == pytest.approx(body["probability_percent"], abs=0.6)  # impacts are rounded to 0.1
    assert body["factors"][0]["feature"] in {"ST_Slope", "ChestPainType"}


def test_predict_low_risk(client):
    body = client.post("/api/predict", json={**LOW_RISK, "save": False}).get_json()
    assert body["prediction"] == 0 and body["band"] == "Low risk"


def test_simulator_mode_skips_explanation(client):
    body = client.post("/api/predict", json={**HIGH_RISK, "save": False, "explain": False}).get_json()
    assert body["factors"] == [] and body["reference_percent"] is None


@pytest.mark.parametrize(
    "change, message",
    [({"Age": "abc"}, "Age must be a number."), ({"Age": 150}, "Age must be between"),
     ({"Sex": "X"}, "Sex must be one of"), ({"Oldpeak": "nan"}, "Oldpeak must be between")],
)
def test_invalid_input_is_rejected(client, change, message):
    response = client.post("/api/predict", json={**HIGH_RISK, **change})
    assert response.status_code == 400
    assert any(message in d for d in response.get_json()["details"])


def test_non_json_body_is_rejected(client):
    assert client.post("/api/predict", data="not json").status_code == 400


def test_bulk_csv_upload(client):
    with open("sample_patients_bulk.csv", "rb") as f:
        data = {"file": (io.BytesIO(f.read()), "patients.csv")}
    body = client.post("/api/predict-bulk", data=data, content_type="multipart/form-data").get_json()
    assert body["total"] == 12 and body["at_risk"] + body["low_risk"] == 12


def test_bulk_missing_columns_rejected(client):
    data = {"file": (io.BytesIO(b"Age,Sex\n50,M\n"), "bad.csv")}
    response = client.post("/api/predict-bulk", data=data, content_type="multipart/form-data")
    assert response.status_code == 400


def test_history_is_saved_and_isolated(client):
    client.delete("/api/history")
    client.post("/api/predict", json={**LOW_RISK, "PatientName": "Test"})
    rows = client.get("/api/history").get_json()
    assert len(rows) == 1 and rows[0]["patient_name"] == "Test"
    client.delete("/api/history")


def test_dashboard_lists_saved_and_held_out_patients(client, config):
    client.delete("/api/history")
    client.post("/api/predict", json={**HIGH_RISK, "PatientName": "Test"})
    body = client.get("/api/dashboard").get_json()
    client.delete("/api/history")
    assert [r["patient_name"] for r in body["saved"]] == ["Test"]

    # The example patients must be exactly the held-out set behind the published test results.
    rows, test = body["example"], config["test_set"]
    assert len(rows) == test["n_positive"] + test["n_negative"]
    assert sum(r["actual"] == 1 and r["prediction"] == 0 for r in rows) == test["FN"]
    assert sum(r["actual"] == 0 and r["prediction"] == 1 for r in rows) == test["FP"]
    assert set(body["saved"][0]) - {"created_at", "patient_name"} <= set(rows[0])


def test_model_info_has_all_reports(client):
    info = client.get("/api/model-info").get_json()
    assert info["model"] == "Random Forest" and info["calibration"] == "sigmoid"
    assert len(info["models"]) == 6
    for key in ("test", "test_ci", "importance", "shap", "fairness"):
        assert info[key], f"{key} missing from /api/model-info"


def test_home_page_renders(client):
    page = client.get("/").get_data(as_text=True)
    assert "Random Forest" in page and "SVM" not in page
