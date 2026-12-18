import argparse

from mlflow import MlflowClient

from registry.config import (
    configure_mlflow,
    MODEL_NAME,
    MODEL_ALIAS
)


def deplacer_alias(version):

    configure_mlflow()

    client = MlflowClient()

    # Vérifier que la version existe
    model_version = client.get_model_version(
        name=MODEL_NAME,
        version=str(version)
    )

    if model_version.status != "READY":

        raise RuntimeError(
            "La version du modele n'est pas prete."
        )

    # Attribuer l'alias Champion
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS,
        version=str(version)
    )

    champion = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS
    )

    print("Modele :", MODEL_NAME)

    print("Alias :", MODEL_ALIAS)

    print("Version Champion :", champion.version)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        type=int,
        required=True
    )

    args = parser.parse_args()

    deplacer_alias(args.version)