"""Shared test setup: project root on sys.path, a throwaway history DB, loaded model."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # scripts use paths relative to the project root

warnings.filterwarnings("ignore", category=UserWarning)

HIGH_RISK = {
    "Age": 58, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 140, "Cholesterol": 0,
    "FastingBS": 1, "RestingECG": "ST", "MaxHR": 110, "ExerciseAngina": "Y",
    "Oldpeak": 2.0, "ST_Slope": "Flat",
}
LOW_RISK = {
    "Age": 35, "Sex": "F", "ChestPainType": "ATA", "RestingBP": 118, "Cholesterol": 190,
    "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 175, "ExerciseAngina": "N",
    "Oldpeak": 0.0, "ST_Slope": "Up",
}


@pytest.fixture(scope="session", autouse=True)
def isolated_history_db(tmp_path_factory):
    """Never let tests write to the real history.db."""
    os.environ["HISTORY_DB"] = str(tmp_path_factory.mktemp("db") / "test_history.db")
    yield


@pytest.fixture(scope="session")
def pipeline():
    from save_model import load_saved_pipeline

    return load_saved_pipeline()


@pytest.fixture(scope="session")
def config():
    from model_selection import load_selected_model

    return load_selected_model()


@pytest.fixture(scope="session")
def client(isolated_history_db):
    import flask_app

    assert str(flask_app.DB_PATH) == os.environ["HISTORY_DB"]
    flask_app.app.testing = True
    return flask_app.app.test_client()
