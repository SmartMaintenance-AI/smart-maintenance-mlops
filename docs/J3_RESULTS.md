# J3 - Entrainement et evaluation

## Modeles compares

- Logistic Regression
- Random Forest
- XGBoost

## Strategie de validation

- Train : 80 %
- Test : 20 %
- Validation croisee stratifiee : 5 folds
- Random state : 42

## Pretraitement

- OneHotEncoder
- StandardScaler
- Pipeline Scikit-learn

## Meilleur modele

A completer avec le resultat de train.py.

## Performances

A completer avec les resultats de metrics.json.

## Conclusion

Le meilleur modele a ete selectionne selon
son Average Precision en validation croisee.

Le pipeline complet est sauvegarde au format PKL.

La prochaine etape consiste a integrer MLflow
pour assurer le suivi des experiences.