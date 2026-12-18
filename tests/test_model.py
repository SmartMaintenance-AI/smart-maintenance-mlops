import pandas as pd
import numpy as np
import pytest

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from training.preprocessing import create_preprocessor
from data.prepare_data import FEATURES

from api.schemas import MaintenanceInput


@pytest.fixture
def trained_model():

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

    return pipeline


@pytest.fixture
def sample():

    return pd.DataFrame([{
        "type": "M",
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": 1500,
        "torque": 40,
        "tool_wear": 100
    }])


def test_features(sample):

    assert list(sample.columns) == FEATURES


def test_api_schema_compatible():

    assert list(
        MaintenanceInput.model_fields.keys()
    ) == FEATURES


def test_model_prediction(trained_model, sample):

    prediction = trained_model.predict(sample)

    assert len(prediction) == 1

    assert prediction[0] in [0, 1]


def test_model_probability(trained_model, sample):

    probabilities = trained_model.predict_proba(sample)

    assert probabilities.shape == (1, 2)

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)


def test_sum_probabilities(trained_model, sample):

    probabilities = trained_model.predict_proba(sample)

    assert np.isclose(
        probabilities[0].sum(),
        1.0
    )