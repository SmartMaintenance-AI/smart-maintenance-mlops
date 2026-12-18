from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent

FEATURES = [
    "type",
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear"
]

TARGET = "machine_failure"


def prepare_data():

    # 1. Charger les données
    df = pd.read_csv(DATA_DIR / "ai4i2020.csv")

    print("Dimensions initiales :", df.shape)

    # 2. Vérifier les valeurs manquantes
    print("\nValeurs manquantes :")
    print(df.isnull().sum())

    if df.isnull().any().any():
        raise ValueError("Le dataset contient des valeurs manquantes.")

    # 3. Supprimer les doublons exacts
    df = df.drop_duplicates()

    # 4. Supprimer les colonnes inutiles
    # et les sources de Data Leakage
    df = df.drop(columns=[
        "UDI",
        "Product ID",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ])

    # 5. Renommer les colonnes
    df = df.rename(columns={
        "Type": "type",
        "Air temperature [K]": "air_temperature",
        "Process temperature [K]": "process_temperature",
        "Rotational speed [rpm]": "rotational_speed",
        "Torque [Nm]": "torque",
        "Tool wear [min]": "tool_wear",
        "Machine failure": "machine_failure"
    })

    # 6. Vérifier les catégories
    if not df["type"].isin(["L", "M", "H"]).all():
        raise ValueError("Type de produit invalide.")

    # 7. Vérifier la variable cible
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Variable cible invalide.")

    # 8. Organiser les colonnes
    df = df[FEATURES + [TARGET]]

    print("\nDimensions finales :", df.shape)

    return df


if __name__ == "__main__":

    df = prepare_data()

    print("\nAperçu des données :")
    print(df.head())

    print("\nDistribution de la variable cible :")
    print(df[TARGET].value_counts())

    print("\nPrétraitement terminé avec succès.")