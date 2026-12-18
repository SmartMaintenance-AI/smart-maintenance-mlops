from fastapi.testclient import TestClient

from api.model.app import app

client = TestClient(app)

valid_data = {
    "type": "M",
    "air_temperature": 300,
    "process_temperature": 310,
    "rotational_speed": 1500,
    "torque": 40,
    "tool_wear": 100
}


def test_home():

    response = client.get("/")

    assert response.status_code == 200

    assert "message" in response.json()


def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "ok"

    assert response.json()["model_loaded"] is False


def test_predict_model_unavailable():

    response = client.post(
        "/predict",
        json=valid_data
    )

    assert response.status_code == 503


def test_invalid_type():

    data = valid_data.copy()

    data["type"] = "X"

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422


def test_negative_tool_wear():

    data = valid_data.copy()

    data["tool_wear"] = -10

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422


def test_missing_field():

    data = valid_data.copy()

    del data["torque"]

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422
