from pathlib import Path
from uuid import uuid4
import hashlib
import os

import pandas as pd

import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_validate

from training.train import create_models
from training.preprocessing import create_preprocessor

from data.prepare_data import FEATURES, TARGET


ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT_DIR / "data/processed/train.csv"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

EXPERIMENT_NAME = "SmartMaintenance-Training"


def train_mlflow():

    # 1. Configuration de MLflow
    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    # 2. Charger les données
    train = pd.read_csv(TRAIN_PATH)

    X_train = train[FEATURES]

    y_train = train[TARGET]

    # Identifiant de cette série d'entraînements
    batch_id = uuid4().hex

    # Empreinte du fichier d'entraînement
    dataset_hash = hashlib.sha256(
        TRAIN_PATH.read_bytes()
    ).hexdigest()

    # 3. Initialiser les modèles du J3
    models = create_models()

    # 4. Configuration de la validation croisée
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "average_precision": "average_precision"
    }

    best_score = -1

    best_model_name = None

    best_run_id = None

    best_model_uri = None

    # 5. Entraîner et enregistrer chaque modèle
    for name, model in models.items():

        with mlflow.start_run(run_name=name) as run:

            print(f"\nEntrainement : {name}")

            # Création du pipeline
            pipeline = Pipeline([
                ("preprocessing", create_preprocessor()),
                ("classifier", model)
            ])

            # Validation croisée
            scores = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                error_score="raise"
            )

            # Enregistrer les paramètres
            mlflow.log_param("model", name)

            mlflow.log_param("random_state", 42)

            mlflow.log_param("cv_folds", 5)

            mlflow.log_param(
                "train_size",
                len(X_train)
            )

            mlflow.log_params({
                f"classifier_{key}": str(value)
                for key, value in model.get_params().items()
            })

            # Enregistrer les métriques
            metrics = {
                "accuracy":
                    float(scores["test_accuracy"].mean()),

                "precision":
                    float(scores["test_precision"].mean()),

                "recall":
                    float(scores["test_recall"].mean()),

                "f1":
                    float(scores["test_f1"].mean()),

                "average_precision":
                    float(scores["test_average_precision"].mean())
            }

            mlflow.log_metrics(metrics)

            mlflow.log_metric(
                "average_precision_std",
                float(
                    scores["test_average_precision"].std()
                )
            )

            # Métadonnées
            mlflow.set_tags({
                "project": "SmartMaintenance AI",
                "dataset": "AI4I 2020",
                "tracking": "manual",
                "author": "BAYAR Oumayma",
                "batch_id": batch_id,
                "dataset_sha256": dataset_hash,
                "evaluation": "stratified_cv_5"
            })

            # Entraînement sur toutes les données train
            pipeline.fit(X_train, y_train)

            # Signature du modèle
            input_example = X_train.head(5)

            signature = infer_signature(
                input_example,
                pipeline.predict(input_example)
            )

            # Enregistrer le modèle complet dans MLflow
            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                signature=signature,
                input_example=input_example,
                serialization_format="cloudpickle"
            )

            # Conserver l'URI pour le Model Registry
            mlflow.set_tag(
                "model_uri",
                model_info.model_uri
            )

            print("Run ID :", run.info.run_id)

            print("Model URI :", model_info.model_uri)

            print("Metriques :", metrics)

            # Sélection du meilleur modèle
            if metrics["average_precision"] > best_score:

                best_score = metrics["average_precision"]

                best_model_name = name

                best_run_id = run.info.run_id

                best_model_uri = model_info.model_uri

    # 6. Résultat final
    print("\n==============================")

    print("Meilleur modele :", best_model_name)

    print("Average Precision :", best_score)

    print("Best Run ID :", best_run_id)

    print("Best Model URI :", best_model_uri)

    print("==============================")

    print("\nEnregistrement MLflow termine.")


if __name__ == "__main__":

    train_mlflow()