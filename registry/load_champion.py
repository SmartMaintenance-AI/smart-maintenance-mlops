import pandas as pd

import mlflow.sklearn

from mlflow import MlflowClient

from registry.config import (
    configure_mlflow,
    MODEL_NAME,
    MODEL_ALIAS
)


def load_champion():

    configure_mlflow()

    client = MlflowClient()

    # Récupérer la version de l'alias Champion
    version = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS
    )

    # Utiliser la version exacte
    model_uri = (
        f"models:/{MODEL_NAME}/{version.version}"
    )

    model = mlflow.sklearn.load_model(model_uri)

    print("Modele charge :", MODEL_NAME)

    print("Version :", version.version)

    return model, version


if __name__ == "__main__":

    model, version = load_champion()

    sample = pd.DataFrame([{
        "type": "M",
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": 1500,
        "torque": 40,
        "tool_wear": 100
    }])

    prediction = int(model.predict(sample)[0])

    probability = float(
        model.predict_proba(sample)[0][1]
    )

    print("Prediction :", prediction)

    print("Score de panne :", probability)