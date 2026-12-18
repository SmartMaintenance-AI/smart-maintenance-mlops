from pathlib import Path
import os

import pandas as pd

import mlflow
import mlflow.sklearn

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from training.preprocessing import create_preprocessor

from data.prepare_data import FEATURES, TARGET


ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT_DIR / "data/processed/train.csv"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)


def train_autolog():

    # 1. Configuration MLflow
    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment("SmartMaintenance-Autolog")

    # 2. Activer Autolog
    mlflow.sklearn.autolog(
        log_models=True,
        log_input_examples=True,
        log_model_signatures=True
    )

    from sklearn.metrics import accuracy_score
    from sklearn.metrics import precision_score
    from sklearn.metrics import recall_score
    from sklearn.metrics import f1_score
    from sklearn.metrics import average_precision_score

    # 3. Charger les données d'entraînement
    train = pd.read_csv(TRAIN_PATH)

    X = train[FEATURES]

    y = train[TARGET]

    # 4. Créer un ensemble de validation
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # 5. Création du modèle
    model = Pipeline([
        ("preprocessing", create_preprocessor()),

        ("classifier", RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    # 6. Démarrer une exécution
    with mlflow.start_run(
        run_name="RandomForest-Autolog"
    ) as run:

        # Entraînement
        model.fit(X_train, y_train)

        # Prédictions sur la validation
        y_pred = model.predict(X_val)

        y_proba = model.predict_proba(X_val)[:, 1]

        # Métriques supplémentaires explicites
        metrics = {
            "val_accuracy":
                float(accuracy_score(y_val, y_pred)),

            "val_precision":
                float(precision_score(
                    y_val, y_pred, zero_division=0
                )),

            "val_recall":
                float(recall_score(
                    y_val, y_pred, zero_division=0
                )),

            "val_f1":
                float(f1_score(
                    y_val, y_pred, zero_division=0
                )),

            "val_average_precision":
                float(average_precision_score(
                    y_val, y_proba
                ))
        }

        mlflow.log_metrics(metrics)

        mlflow.set_tags({
            "project": "SmartMaintenance AI",
            "author": "LAHOUEL Manar",
            "tracking": "autolog",
            "evaluation": "holdout_validation"
        })

        print("\nRun ID :", run.info.run_id)

        print("\nMetriques de validation :")

        for name, value in metrics.items():

            print(f"{name} : {value:.4f}")

    print("\nAutolog termine avec succes.")


if __name__ == "__main__":

    train_autolog()