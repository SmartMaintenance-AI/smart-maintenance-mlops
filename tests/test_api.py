import json

import joblib
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from api.app import create_app
from training.preprocessing import create_preprocessor


valid_data = {
    "type": "M",
    "air_temperature": 300,
    "process_temperature": 310,
    "rotational_speed": 1500,
    "torque": 40,
    "tool_wear": 100
}


@pytest.fixture
def client_without_model(tmp_path):

    model_path = tmp_path / "champion.pkl"

    app = create_app(model_path)

    with TestClient(app) as client:

        yield client


@pytest.fixture
def client_with_model(tmp_path):

    X = pd.DataFrame({
        "type": ["L", "M", "H", "L", "M", "H"],

        "air_temperature": [
            298, 300, 301, 305, 306, 307
        ],

        "process_temperature": [
            308, 310, 311, 312, 313, 314
        ],

        "rotational_speed": [
            1500, 1600, 1550, 1200, 1250, 1300
        ],

        "torque": [
            35, 40, 38, 65, 70, 68
        ],

        "tool_wear": [
            10, 30, 50, 200, 220, 240
        ]
    })

    y = [0, 0, 0, 1, 1, 1]

    pipeline = Pipeline([
        ("preprocessing", create_preprocessor()),
        ("classifier", LogisticRegression())
    ])

    pipeline.fit(X, y)

    model_path = tmp_path / "champion.pkl"

    joblib.dump(pipeline, model_path)

    metadata = {
        "model_name": "SmartMaintenanceModel",
        "version": "1",
        "alias": "Champion",
        "run_id": "test-run"
    }

    metadata_path = tmp_path / "champion.json"

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    app = create_app(model_path)

    with TestClient(app) as client:

        yield client


def test_home(client_without_model):

    response = client_without_model.get("/")

    assert response.status_code == 200

    assert "message" in response.json()


def test_health(client_without_model):

    response = client_without_model.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "ok"

    assert response.json()["model_loaded"] is False


def test_predict_model_unavailable(client_without_model):

    response = client_without_model.post(
        "/predict",
        json=valid_data
    )

    assert response.status_code == 503


def test_invalid_type(client_with_model):

    data = valid_data.copy()

    data["type"] = "X"

    response = client_with_model.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422


def test_negative_tool_wear(client_with_model):

    data = valid_data.copy()

    data["tool_wear"] = -10

    response = client_with_model.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422


def test_missing_field(client_with_model):

    data = valid_data.copy()

    del data["torque"]

    response = client_with_model.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422


def test_predict_success(client_with_model):

    health = client_with_model.get("/health")

    assert health.json()["model_loaded"] is True

    response = client_with_model.post(
        "/predict",
        json=valid_data
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]

    assert 0 <= result["probability"] <= 1

    assert "message" in result


def test_model_info(client_with_model):

    response = client_with_model.get("/model-info")

    assert response.status_code == 200

    assert response.json()["alias"] == "Champion"

    assert response.json()["version"] == "1"