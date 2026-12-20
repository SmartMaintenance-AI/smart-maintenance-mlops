import os
import pytest

from fastapi.testclient import TestClient
from api.app import app


@pytest.mark.skipif(
    os.getenv("CI_MODEL_REQUIRED") != "1",
    reason="Test reserve a la CI avec modele exporte"
)
def test_model_loaded():

    with TestClient(app) as client:

        response = client.get("/health")

        assert response.status_code == 200

        data = response.json()

        assert data["model_loaded"] is True


def test_openapi():

    with TestClient(app) as client:

        response = client.get("/openapi.json")

        assert response.status_code == 200

        paths = response.json()["paths"]

        assert "/health" in paths
        assert "/predict" in paths