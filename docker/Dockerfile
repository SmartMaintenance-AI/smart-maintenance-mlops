# Image Python de base
FROM python:3.13-slim

# Variables d'environnement
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Dossier de travail
WORKDIR /app

# Dependances systeme pour XGBoost
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Copier les requirements
COPY requirements.txt requirements-dev.txt ./

# Installer les dependances Python
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements-dev.txt

# Copier le projet
COPY . .

# Creer les dossiers necessaires
RUN mkdir -p /app/api/model \
    /app/data/processed \
    /app/reports \
    /mlflow

# Port FastAPI
EXPOSE 8000

# Demarrer FastAPI
CMD ["python", "-m", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]