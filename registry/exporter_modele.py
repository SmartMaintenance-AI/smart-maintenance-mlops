from pathlib import Path
import json

import joblib

from registry.load_champion import load_champion

from registry.config import (
    MODEL_NAME,
    MODEL_ALIAS
)


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "api/model/champion.pkl"

METADATA_PATH = ROOT_DIR / "api/model/champion.json"


def exporter_modele():

    # 1. Charger le modèle Champion
    model, version = load_champion()

    # 2. Créer le dossier model
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 3. Exporter le pipeline complet
    joblib.dump(model, MODEL_PATH)

    # 4. Préparer les métadonnées
    metadata = {
        "model_name": MODEL_NAME,
        "version": str(version.version),
        "alias": MODEL_ALIAS,
        "run_id": (
            version.tags.get("source_run_id")
            or version.run_id
        )
    }

    # 5. Exporter les métadonnées
    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("Modele exporte :", MODEL_PATH)

    print("Metadonnees :", METADATA_PATH)

    print("Version exportee :", version.version)

    print("Export termine avec succes.")


if __name__ == "__main__":

    exporter_modele()