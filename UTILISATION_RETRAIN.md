# Guide d'utilisation : Ré-entraînement avec nouveaux hyperparamètres

## Vue d'ensemble

Chaque handler spécialisé dispose maintenant d'une fonction `retrain_and_save` qui permet de ré-entraîner et sauvegarder un modèle avec de nouveaux hyperparamètres en une seule étape.

## Fonctionnalités

- ✅ Création automatique du modèle avec nouveaux hyperparamètres
- ✅ Entraînement sur les données fournies
- ✅ Évaluation automatique
- ✅ Sauvegarde du modèle
- ✅ Sauvegarde des métadonnées (hyperparamètres, accuracy, timestamp)

## Utilisation

### 1. Régression Logistique

```python
from model_handlers import logistic_regression_handler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Charger et préparer les données
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Ré-entraîner avec nouveaux hyperparamètres
model, accuracy, filepath = logistic_regression_handler.retrain_and_save(
    X_train_scaled,
    y_train,
    X_test_scaled,
    y_test,
    "models/logistic_regression_custom.pkl",
    C=10.0,           # Nouveau hyperparamètre
    max_iter=2000,    # Nouveau hyperparamètre
    solver="lbfgs"
)
```

### 2. Random Forest

```python
from model_handlers import random_forest_handler

model, accuracy, filepath = random_forest_handler.retrain_and_save(
    X_train_scaled,
    y_train,
    X_test_scaled,
    y_test,
    "models/random_forest_custom.pkl",
    n_estimators=300,  # Nouveau hyperparamètre
    max_depth=25,      # Nouveau hyperparamètre
    min_samples_split=3
)
```

### 3. SVM

```python
from model_handlers import svm_handler

model, accuracy, filepath = svm_handler.retrain_and_save(
    X_train_scaled,
    y_train,
    X_test_scaled,
    y_test,
    "models/svm_custom.pkl",
    C=100.0,          # Nouveau hyperparamètre
    gamma="scale",
    kernel="rbf"
)
```

### 4. TensorFlow

```python
from model_handlers import tensorflow_handler

model, accuracy, filepath = tensorflow_handler.retrain_and_save(
    X_train_scaled,
    y_train,
    X_test_scaled,
    y_test,
    "models/tensorflow_custom.keras",
    input_shape=784,
    num_classes=10,
    epochs=30,                    # Nouveau hyperparamètre
    batch_size=64,                # Nouveau hyperparamètre
    hidden_layers=[512, 256, 128], # Nouveau hyperparamètre
    dropout_rate=0.4,             # Nouveau hyperparamètre
    activation="relu"
)
```

## Métadonnées sauvegardées

Chaque modèle sauvegardé est accompagné d'un fichier `*_metadata.json` contenant :

```json
{
  "model_name": "logistic_regression",
  "hyperparameters": {
    "C": 10.0,
    "max_iter": 2000,
    "solver": "lbfgs"
  },
  "accuracy": 0.9234,
  "timestamp": "2024-01-15T10:30:45.123456",
  "filepath": "models/logistic_regression_custom.pkl"
}
```

## Exemple complet

Voir le fichier `example_retrain_handler.py` pour des exemples complets d'utilisation.

## Alternative : Script de ré-entraînement en lot

Pour ré-entraîner plusieurs modèles à la fois avec un fichier de configuration JSON :

```bash
python retrain_models.py --config hyperparameters_config_example.json
```

Ou pour un modèle spécifique :

```bash
python retrain_models.py --models logistic_regression --config my_config.json
```

