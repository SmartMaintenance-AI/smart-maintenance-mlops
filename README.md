# SmartMaintenance AI

## Présentation

SmartMaintenance AI est un projet de maintenance prédictive industrielle utilisant le Machine Learning et les pratiques MLOps.

L'objectif est de détecter le risque de panne des machines industrielles à partir de leurs conditions de fonctionnement.

## Équipe

- BAYAR Oumayma : Data Science, Machine Learning et MLflow.
- LAHOUEL Manar : FastAPI, Docker, CI/CD et déploiement.

## Dataset

- AI4I 2020 Predictive Maintenance Dataset
- Source : UCI Machine Learning Repository
- Nombre d'observations : 10 000
- Nombre de colonnes : 14
- Variable cible : Machine failure
- Type : Classification binaire

Lien : https://archive.ics.uci.edu/dataset/601/ai4i

## Technologies

Python, Pandas, Scikit-learn, MLflow, FastAPI, Docker, GitHub Actions, Jenkins, GHCR et Kubernetes.

## Architecture

Dataset → Data Preparation → Machine Learning → MLflow → Model Registry → FastAPI → Docker → CI/CD → GHCR → Kubernetes.

## Contexte académique

École Polytechnique de Sousse

Module : MLOps

Année universitaire : 2026-2027

Enseignant : Bilel Amdouni.
## CI/CD avec GitHub Actions

![CI/CD](https://github.com/SmartMaintenance-AI/smart-maintenance-mlops/actions/workflows/ci.yml/badge.svg?branch=develop)

Le projet utilise GitHub Actions pour automatiser :

- La préparation des données
- L'entraînement des modèles
- La gestion du modèle Champion
- Les tests automatisés
- La construction Docker
- La publication sur GHCR

### Déploiement depuis GHCR

```bash
docker pull ghcr.io/smartmaintenance-ai/smart-maintenance-mlops:develop

docker run -d --name smartmaintenance-cicd \
  -p 127.0.0.1:8001:8000 \
  ghcr.io/smartmaintenance-ai/smart-maintenance-mlops:develop
```

### Documentation API

http://127.0.0.1:8001/docs