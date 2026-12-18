# J4 - MLflow Tracking

## Objectif

Assurer la tracabilite des experiences
de Machine Learning avec MLflow.

## Architecture

- Tracking Server : http://127.0.0.1:5000
- Backend Store : SQLite
- Artifact Store : mlartifacts/

## Experiences

### SmartMaintenance-Training

- Logistic Regression
- Random Forest
- XGBoost

Tracking manuel avec validation croisee
stratifiee a cinq folds.

### SmartMaintenance-Autolog

- Random Forest

Enregistrement automatique des parametres,
des metriques et du modele.

## Meilleur modele

- Nom : A completer
- Average Precision : A completer
- Run ID : A completer
- Model URI : A completer

## Conclusion

MLflow permet de suivre les experiences,
de comparer les modeles et de sauvegarder
les pipelines entraines.

La prochaine etape consiste a enregistrer
le meilleur modele dans le Model Registry.