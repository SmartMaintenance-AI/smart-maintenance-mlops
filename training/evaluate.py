from pathlib import Path
import json

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

from data.prepare_data import FEATURES, TARGET


ROOT_DIR = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT_DIR / "data/processed/test.csv"

MODEL_PATH = ROOT_DIR / "api/model/model.pkl"

REPORTS_DIR = ROOT_DIR / "reports"


def evaluate_model():

    # 1. Charger les données de test
    test = pd.read_csv(TEST_PATH)

    X_test = test[FEATURES]

    y_test = test[TARGET]

    # 2. Charger le modèle généré localement
    model = joblib.load(MODEL_PATH)

    # 3. Effectuer les prédictions
    y_pred = model.predict(X_test)

    y_proba = model.predict_proba(X_test)[:, 1]

    # 4. Calculer les métriques
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),

        "precision": float(
            precision_score(y_test, y_pred, zero_division=0)
        ),

        "recall": float(
            recall_score(y_test, y_pred, zero_division=0)
        ),

        "f1_score": float(
            f1_score(y_test, y_pred, zero_division=0)
        ),

        "average_precision": float(
            average_precision_score(y_test, y_proba)
        ),

        "roc_auc": float(
            roc_auc_score(y_test, y_proba)
        )
    }

    print("\nPerformances du modele :")

    for name, value in metrics.items():

        print(f"{name} : {value:.4f}")

    # 5. Rapport de classification
    print("\nClassification Report :")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Sans panne", "Avec panne"],
            zero_division=0
        )
    )

    # 6. Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)

    print("\nMatrice de confusion :")
    print(cm)

    # 7. Création du dossier reports
    REPORTS_DIR.mkdir(exist_ok=True)

    # 8. Visualisation
    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Sans panne", "Avec panne"],
        yticklabels=["Sans panne", "Avec panne"]
    )

    plt.xlabel("Prediction")

    plt.ylabel("Valeur reelle")

    plt.title("Matrice de confusion - SmartMaintenance AI")

    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    # 9. Sauvegarder les métriques
    with open(
        REPORTS_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    print("\nEvaluation terminee avec succes.")


if __name__ == "__main__":

    evaluate_model()