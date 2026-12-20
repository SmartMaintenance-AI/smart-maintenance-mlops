import os

from mlflow import MlflowClient


MODEL_NAME = "SmartMaintenanceModel"
MODEL_ALIAS = "Champion"


def assign_champion():

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

    client = MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri
    )

    versions = client.search_model_versions(
        f"name = '{MODEL_NAME}'"
    )

    # La CI utilise un registre MLflow neuf.
    if len(versions) != 1:
        raise RuntimeError(
            f"Une seule version attendue dans la CI, "
            f"{len(versions)} trouvee(s)"
        )

    version = versions[0]

    if version.status != "READY":
        raise RuntimeError(
            f"La version {version.version} n'est pas disponible"
        )

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS,
        version=str(version.version)
    )

    champion = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS
    )

    print("Alias Champion attribue avec succes")
    print(f"Modele : {MODEL_NAME}")
    print(f"Version : {champion.version}")
    print(f"Alias : {MODEL_ALIAS}")


if __name__ == "__main__":
    assign_champion()