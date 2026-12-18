from pathlib import Path

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_validate

from xgboost import XGBClassifier

from training.preprocessing import create_preprocessor
from data.prepare_data import FEATURES, TARGET


ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT_DIR / "data/processed/train.csv"

MODEL_PATH = ROOT_DIR / "api/model/model.pkl"

RANDOM_STATE = 42


def create_models():

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            scale_pos_weight=10,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=2
        )
    }

    return models


def train_models():

    # 1. Charger les données d'entraînement
    train = pd.read_csv(TRAIN_PATH)

    X_train = train[FEATURES]

    y_train = train[TARGET]

    print("Dimensions de X_train :", X_train.shape)

    print("\nDistribution des classes :")
    print(y_train.value_counts())

    # 2. Initialiser les modèles
    models = create_models()

    results = []

    best_score = -1

    best_model = None

    best_model_name = None

    # 3. Validation croisée stratifiée
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "average_precision": "average_precision"
    }

    # 4. Comparaison des modèles
    for name, model in models.items():

        print(f"\nEntrainement : {name}")

        pipeline = Pipeline([
            ("preprocessing", create_preprocessor()),
            ("classifier", model)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            error_score="raise"
        )

        result = {
            "model": name,
            "accuracy": scores["test_accuracy"].mean(),
            "precision": scores["test_precision"].mean(),
            "recall": scores["test_recall"].mean(),
            "f1": scores["test_f1"].mean(),
            "average_precision":
                scores["test_average_precision"].mean()
        }

        results.append(result)

        print(pd.Series(result))

        # 5. Sélection du meilleur modèle
        if result["average_precision"] > best_score:

            best_score = result["average_precision"]

            best_model = pipeline

            best_model_name = name

    # 6. Afficher les résultats
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="average_precision",
        ascending=False
    )

    print("\nComparaison des modeles :")
    print(results_df.to_string(index=False))

    print("\nMeilleur modele :", best_model_name)

    # 7. Entraîner le meilleur modèle
    # sur toutes les données d'entraînement
    best_model.fit(X_train, y_train)

    # 8. Sauvegarder le modèle
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(best_model, MODEL_PATH)

    # 9. Sauvegarder les résultats
    reports_dir = ROOT_DIR / "reports"

    reports_dir.mkdir(exist_ok=True)

    results_df.to_csv(
        reports_dir / "model_comparison.csv",
        index=False
    )

    print("\nModele sauvegarde :", MODEL_PATH)

    print("\nEntrainement termine avec succes.")


if __name__ == "__main__":

    train_models()