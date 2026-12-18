import argparse

import mlflow

from registry.config import (
    configure_mlflow,
    EXPERIMENT_NAME,
    MODEL_NAME
)


def register_best_model(run_id=None):

    # 1. Configuration de MLflow
    configure_mlflow()

    # 2. Récupération de l'expérience
    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:

        raise RuntimeError(
            "Experience MLflow introuvable."
        )

    # 3. Récupération des Runs
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' "
            "AND tags.evaluation = 'stratified_cv_5'"
        ),
        order_by=[
            "metrics.average_precision DESC"
        ]
    )

    if runs.empty:

        raise RuntimeError("Aucun Run disponible.")

    runs = runs.dropna(
        subset=[
            "metrics.average_precision",
            "tags.model_uri"
        ]
    )

    # Sélection facultative d'un Run précis
    if run_id:

        runs = runs[runs["run_id"] == run_id]

    if runs.empty:

        raise RuntimeError(
            "Aucun modele disponible pour la selection."
        )

    # 4. Sélection du meilleur Run
    best_run = runs.iloc[0]

    model_name = best_run["params.model"]

    best_run_id = best_run["run_id"]

    model_uri = best_run["tags.model_uri"]

    score = best_run["metrics.average_precision"]

    print("Modele selectionne :", model_name)

    print("Run ID :", best_run_id)

    print("Model URI :", model_uri)

    print("Average Precision :", score)

    # 5. Enregistrement dans Model Registry
    version = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME,
        tags={
            "algorithm": model_name,
            "source_run_id": best_run_id,
            "average_precision": str(score)
        }
    )

    print("\nEnregistrement termine")

    print("Nom :", version.name)

    print("Version :", version.version)

    print("Statut :", version.status)

    return version


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--run-id", default=None)

    args = parser.parse_args()

    register_best_model(args.run_id)