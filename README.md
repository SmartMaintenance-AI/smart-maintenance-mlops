# SmartMaintenance AI

**Maintenance prédictive industrielle avec Machine Learning et MLOps**

[![CI/CD](https://github.com/SmartMaintenance-AI/smart-maintenance-mlops/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/SmartMaintenance-AI/smart-maintenance-mlops/actions)

## 1. Présentation

SmartMaintenance AI estime le risque de panne d'une machine industrielle à partir de ses conditions de fonctionnement. Le projet couvre la préparation des données, l'entraînement et l'évaluation, le suivi des expériences, la mise à disposition du modèle par une API et son déploiement Kubernetes.

Il s'agit d'un prototype académique de classification binaire, et non d'une certification de fiabilité en production industrielle.

## 2. Équipe et contexte académique

| Membre | Responsabilités principales |
|---|---|
| BAYAR Oumayma | Data Science, prétraitement, Machine Learning, MLflow, intégration Jenkins et déploiement Kubernetes |
| LAHOUEL Manar | FastAPI, tests de l’API, Docker et Docker Compose, CI/CD GitHub Actions et publication GHCR |

- École Polytechnique de Sousse
- Module : MLOps
- Enseignant : Bilel Amdouni
- Année universitaire : 2026–2027

Dépôt : [SmartMaintenance-AI/smart-maintenance-mlops](https://github.com/SmartMaintenance-AI/smart-maintenance-mlops)

## 3. Données

- Dataset : AI4I 2020 Predictive Maintenance Dataset
- Source : [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i)
- 10 000 observations et 14 colonnes
- Données synthétiques inspirées des conditions industrielles
- Cible : `Machine failure` (0 : absence de panne, 1 : panne)
- Mesures : températures air et procédé, vitesse de rotation, couple, usure d'outil, type de produit

Les identifiants et les indicateurs de modes de panne qui révèlent la cible ne doivent pas être utilisés comme prédicteurs.

## 4. Modèles et évaluation

Modèles comparés :

- Logistic Regression
- Random Forest
- XGBoost

Protocole : séparation train/test 80 % / 20 %, validation croisée stratifiée à 5 folds, random state 42 ; pipeline Scikit-learn comprenant OneHotEncoder et StandardScaler.

Le meilleur modèle est sélectionné selon l'Average Precision en validation croisée. Le pipeline entraîné est sauvegardé au format PKL. Le jeu de test séparé permet d'évaluer le modèle retenu.

### Résultats comparatifs

Les scores ci-dessous sont exprimés en pourcentage, arrondis à deux décimales.

| Modèle | Accuracy | Precision | Recall | F1-score | Average Precision |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **97,85 %** | 65,53 % | 77,85 % | **71,05 %** | **76,62 %** |
| Random Forest | 97,83 % | **70,40 %** | 62,38 % | 66,00 % | 73,50 % |
| Logistic Regression | 82,25 % | 13,74 % | **80,44 %** | 23,46 % | 44,09 % |

**Modèle retenu : XGBoost**, car il obtient la meilleure Average Precision (76,62 %) ainsi que le meilleur F1-score (71,05 %). Random Forest présente la meilleure précision et Logistic Regression le meilleur rappel, mais avec davantage de faux positifs parmi ses prédictions positives. 

L'Average Precision est le critère de sélection du projet et résume la courbe précision-rappel. Elle est particulièrement utile pour évaluer les performances lorsque la classe panne est minoritaire.

Source : tableau de résultats comparatifs transmis par l’équipe. Le périmètre exact de ces scores (validation croisée ou jeu de test) doit être confirmé dans le script d'évaluation avant de les présenter comme des scores de test. L'alias Champion actif dans le Registry reste à vérifier si nécessaire.

## 5. Architecture de la chaîne MLOps

```mermaid
flowchart TD
    A[Dataset AI4I 2020] --> B[Préparation des données]
    B --> C[Entraînement et évaluation]
    C --> D[MLflow Tracking]
    D --> E[Model Registry / Champion]
    E --> F[API FastAPI]
    F --> G[Image Docker]
    H[GitHub Actions] --> B
    H --> C
    H --> I[Tests automatisés]
    I --> G
    J[Jenkins Multibranch] --> I
    J --> G
    G --> K[GHCR]
    K --> L[Déploiement Kubernetes local]
    L --> M[Service et 2 replicas FastAPI]
```

GitHub Actions et Jenkins automatisent les vérifications. GitHub Actions publie les images sur GHCR lors des pushes sur la branche develop. Kubernetes consomme l'image publiée ; le déploiement local est réalisé avec kubectl.

## 6. Organisation du dépôt

Principaux dossiers et fichiers (à comparer à l'arborescence de la branche develop avant remise) :

```text
smart-maintenance-mlops/
├── .github/workflows/       # GitHub Actions (ci.yml)
├── api/                     # API FastAPI
├── data/                    # Préparation et séparation des données
├── training/                # Entraînement et évaluation ML
├── ci/                      # Scripts du pipeline CI
├── docker/                  # Dockerfile
├── k8s/                     # Namespace, ConfigMap, Deployment, Service
├── tests/                   # Tests automatisés
├── docs/                    # Documentation et captures
├── Jenkinsfile              # Pipeline Jenkins
├── docker-compose.yml       # Services locaux
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

## 7. MLflow

- Tracking local : http://127.0.0.1:5000 (configuration J4).
- Backend : SQLite, artéfacts : mlartifacts/.
- Expérience SmartMaintenance-Training : tracking manuel des trois modèles.
- Expérience SmartMaintenance-Autolog : suivi automatique de Random Forest.
- Model Registry : gestion des versions et de l'alias Champion.

Avec Docker Compose, le port exposé de MLflow peut être différent (5001 dans l'environnement testé).

## 8. Lancement local

Prérequis : Git, Docker Desktop, Docker Compose. Pour les scripts Python locaux : Python 3.13 et un environnement virtuel.

```bash
git clone https://github.com/SmartMaintenance-AI/smart-maintenance-mlops.git
cd smart-maintenance-mlops
git switch develop
docker compose up -d --build
docker compose ps
```

Le port API dépend de la configuration Compose. Dans l'environnement testé : http://127.0.0.1:8000/docs.

## 9. CI/CD

### GitHub Actions

Le workflow `.github/workflows/ci.yml` automatise la préparation, l'entraînement, la sélection du Champion, les tests, la construction Docker et la publication des images GHCR.

Commande CI utilisée dans le projet (shell Bash Linux ou Git Bash adapté à Docker) :

```bash
bash ci/run-ci.sh smart-maintenance-mlops:ci
```

### Jenkins

Le Jenkinsfile définit le checkout, la vérification de Docker et des fichiers, l'entraînement et les tests, puis la vérification de l'image. BuildKit/Buildx permet la construction Docker. Le pipeline multibranche reçoit les notifications GitHub via webhook.

### Image GHCR

Si le package est privé, s'authentifier avec `docker login ghcr.io` et un token autorisé à lire le package, sans l'écrire dans le dépôt.

```bash
docker pull ghcr.io/smartmaintenance-ai/smart-maintenance-mlops:develop

docker run -d --name smartmaintenance-cicd \
  -p 127.0.0.1:8001:8000 \
  ghcr.io/smartmaintenance-ai/smart-maintenance-mlops:develop
```

Documentation : http://127.0.0.1:8001/docs

## 10. Kubernetes

Prérequis : cluster actif et contexte kubectl correct. Pour une image privée, créer le secret de type docker-registry `ghcr-secret` dans le namespace `smartmaintenance` avec un token autorisé ; le Deployment doit le référencer via `imagePullSecrets`. Ne jamais versionner ce secret.

```bash
kubectl config current-context
kubectl get nodes
kubectl apply -f k8s/namespace.yaml
kubectl apply -n smartmaintenance -f k8s/configmap.yaml
kubectl apply -n smartmaintenance -f k8s/deployment.yaml
kubectl apply -n smartmaintenance -f k8s/service.yaml
kubectl rollout status deployment/smartmaintenance-api -n smartmaintenance
kubectl get all -n smartmaintenance
```

Accès local à l'API (choisir un port libre) :

```bash
kubectl port-forward -n smartmaintenance service/smartmaintenance-service 8003:8000
```

Dans un autre terminal, tester :

- Swagger : http://127.0.0.1:8003/docs
- Health check : http://127.0.0.1:8003/health
- Informations modèle : http://127.0.0.1:8003/model-info
- Prédiction : POST /predict selon le schéma OpenAPI

## 11. Validations observées

Le 31 décembre 2026, les captures et logs de l'équipe montrent :

- GitHub Actions et Jenkins : 2 checks réussis.
- Jenkins build #4 : toutes les étapes réussies, durée totale d'environ 18 minutes.
- GHCR : téléchargement de l'image develop réussi.
- Kubernetes : nœud Ready, déploiement 2/2, deux pods Running et 0 redémarrage à la date du contrôle.

Les métriques comparatives des modèles figurent en section 4. Un exemple de prédiction HTTP réussie reste à documenter.

## 12. Sécurité et reproductibilité

- Ne pas commiter de PAT GitHub, identifiants Jenkins, fichiers .env secrets, kubeconfig ni manifests contenant les secrets GHCR.
- Utiliser les secrets GitHub Actions et les credentials Jenkins.
- Utiliser un secret Kubernetes créé séparément dans le bon namespace.
- Conserver une arborescence par étape, des scripts reproductibles et une documentation à jour.
- Vérifier le contenu et l'historique Git avant la remise ; révoquer tout secret qui aurait été exposé.
- Préférer une référence d'image liée au commit pour un déploiement reproductible.
