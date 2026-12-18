import os

import mlflow
import mlflow.sklearn
import pandas as pd


TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

EXPERIMENT_NAME = "SmartMaintenance-Training"


def lire_runs():

    # 1. Connexion au serveur
    mlflow.set_tracking_uri(TRACKING_URI)

    # 2. Récupérer l'expérience
    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:

        raise RuntimeError(
            "Experience introuvable. "
            "Executez train_mlflow.py."
        )

    # 3. Récupérer les Runs terminés
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[
            "metrics.average_precision DESC"
        ]
    )

    if runs.empty:

        raise RuntimeError("Aucun Run disponible.")

    # 4. Garder les Runs ayant un modèle enregistré
    runs = runs.dropna(
        subset=[
            "metrics.average_precision",
            "tags.model_uri"
        ]
    )

    if runs.empty:

        raise RuntimeError("Aucun modele disponible.")

    # 5. Afficher les résultats
    colonnes = [
        "run_id",
        "params.model",
        "metrics.accuracy",
        "metrics.precision",
        "metrics.recall",
        "metrics.f1",
        "metrics.average_precision"
    ]

    print("\nClassement des modeles :")

    print(runs[colonnes].to_string(index=False))

    # 6. Récupérer le meilleur Run
    best_run = runs.iloc[0]

    best_run_id = best_run["run_id"]

    model_uri = best_run["tags.model_uri"]

    print("\nMeilleur modele :")

    print(best_run["params.model"])

    print("\nBest Run ID :")

    print(best_run_id)

    print("\nAverage Precision :")

    print(best_run["metrics.average_precision"])

    print("\nModel URI :")

    print(model_uri)

    # 7. Vérifier le chargement du modèle
    model = mlflow.sklearn.load_model(model_uri)

    # 8. Effectuer une prédiction de vérification
    sample = pd.DataFrame([{
        "type": "M",
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": 1500,
        "torque": 40,
        "tool_wear": 100
    }])

    prediction = model.predict(sample)

    probability = model.predict_proba(sample)[0][1]

    print("\nPrediction :", int(prediction[0]))

    print("Score de panne :", float(probability))

    assert int(prediction[0]) in [0, 1]

    assert 0 <= probability <= 1

    print("\nChargement du modele verifie.")


if __name__ == "__main__":

    lire_runs()