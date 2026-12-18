from fastapi import FastAPI, HTTPException

from api.model.schemas import (
    MaintenanceInput,
    MaintenanceOutput
)

app = FastAPI(
    title="SmartMaintenance AI",
    description="API de prediction des pannes industrielles",
    version="1.0.0"
)


@app.get("/")
def home():

    return {
        "message": "Bienvenue dans SmartMaintenance AI"
    }


@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": False
    }


@app.post("/predict", response_model=MaintenanceOutput)
def predict(data: MaintenanceInput):

    raise HTTPException(
        status_code=503,
        detail="Le modele n'est pas encore disponible."
    )