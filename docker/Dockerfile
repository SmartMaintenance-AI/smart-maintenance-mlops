# Image Python de base
FROM python:3.13-slim
LABEL org.opencontainers.image.source="https://github.com/SmartMaintenance-AI/smart-maintenance-mlops"
# Variables d'environnement
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Dossier de travail
WORKDIR /app

# Dependances systeme pour XGBoost
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Copier les requirements
COPY requirements.txt requirements-dev.txt ./

# Installation propre depuis PyPI
RUN python -m pip --isolated install \
    --index-url https://pypi.org/simple \
    --no-cache-dir \
    --prefer-binary \
    -r requirements-dev.txt

# Verification de la compatibilite des dependances
RUN python -m pip check

# Verification des bibliotheques principales
RUN python -c "import numpy; import pandas; import sklearn; import xgboost; import sqlalchemy; import mlflow.server; import fastapi; import uvicorn; print('Toutes les bibliotheques fonctionnent')"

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