from pathlib import Path
from contextlib import asynccontextmanager
import json

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException

from api.schemas import (
    MaintenanceInput,
    MaintenanceOutput
)


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "model"
    / "champion.pkl"
)


def create_app(model_path=MODEL_PATH):

    model_path = Path(model_path)

    metadata_path = model_path.with_suffix(".json")

    # Chargement du modèle au démarrage
    @asynccontextmanager
    async def lifespan(app: FastAPI):

        app.state.model = None

        app.state.model_info = None

        if model_path.exists() and metadata_path.exists():

            app.state.model = joblib.load(model_path)

            with open(
                metadata_path,
                "r",
                encoding="utf-8"
            ) as file:

                app.state.model_info = json.load(file)

            print("Modele Champion charge avec succes.")

        else:

            print("Modele Champion non disponible.")

        yield

        app.state.model = None

    app = FastAPI(
        title="SmartMaintenance AI",
        description="API de prediction des pannes industrielles",
        version="2.0.0",
        lifespan=lifespan
    )

    # Endpoint principal
    @app.get("/")
    def home():

        return {
            "message": "Bienvenue dans SmartMaintenance AI"
        }

    # Vérification de l'état de l'API
    @app.get("/health")
    def health():

        return {
            "status": "ok",
            "model_loaded": app.state.model is not None
        }

    # Informations sur le modèle
    @app.get("/model-info")
    def model_info():

        if app.state.model is None:

            raise HTTPException(
                status_code=503,
                detail="Modele Champion non disponible."
            )

        return app.state.model_info

    # Prédiction
    @app.post(
        "/predict",
        response_model=MaintenanceOutput
    )
    def predict(data: MaintenanceInput):

        if app.state.model is None:

            raise HTTPException(
                status_code=503,
                detail="Le modele n'est pas disponible."
            )

        # Convertir les données JSON en DataFrame
        input_data = pd.DataFrame([
            data.model_dump()
        ])

        # Effectuer la prédiction
        prediction = int(
            app.state.model.predict(input_data)[0]
        )

        probability = float(
            app.state.model.predict_proba(input_data)[0][1]
        )

        # Préparer le message
        if prediction == 1:

            message = "Risque de panne detecte"

        else:

            message = "Fonctionnement normal"

        return MaintenanceOutput(
            prediction=prediction,
            probability=probability,
            message=message
        )

    return app


app = create_app()