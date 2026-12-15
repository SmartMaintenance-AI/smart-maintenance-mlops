from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

DATA_DIR = Path(__file__).resolve().parent

url = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)

zip_path = DATA_DIR / "dataset.zip"

urlretrieve(url, zip_path)

with ZipFile(zip_path, "r") as fichier:
    fichier.extract("ai4i2020.csv", DATA_DIR)

zip_path.unlink()

print("Dataset téléchargé avec succès !")
print("Emplacement :", DATA_DIR / "ai4i2020.csv")