from sklearn.model_selection import train_test_split

from data.prepare_data import prepare_data, DATA_DIR, TARGET


def split_data():

    # Charger les données préparées
    df = prepare_data()

    # Séparation stratifiée
    train, test = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df[TARGET]
    )

    # Créer le dossier processed
    output_dir = DATA_DIR / "processed"

    output_dir.mkdir(exist_ok=True)

    # Sauvegarder les données
    train.to_csv(
        output_dir / "train.csv",
        index=False
    )

    test.to_csv(
        output_dir / "test.csv",
        index=False
    )

    print("\nTrain :", train.shape)
    print("Test :", test.shape)

    print("\nDistribution Train :")
    print(train[TARGET].value_counts())

    print("\nDistribution Test :")
    print(test[TARGET].value_counts())

    print("\nSéparation terminée avec succès.")

    return train, test


if __name__ == "__main__":

    split_data()