import os
import mlflow


TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

EXPERIMENT_NAME = "SmartMaintenance-Training"

MODEL_NAME = "SmartMaintenanceModel"

MODEL_ALIAS = "Champion"


def configure_mlflow():

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_registry_uri(TRACKING_URI)