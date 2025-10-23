# Documentation API - Projet MNIST

## 📚 Vue d'ensemble

Cette documentation décrit l'API complète du projet de reconnaissance de chiffres manuscrits utilisant scikit-learn et TensorFlow avec le dataset MNIST.

## 🗂️ Structure des modules

### `main.py` - Script principal
Script d'orchestration principal qui coordonne l'entraînement complet des modèles.

#### `main()`
Fonction principale qui exécute le pipeline complet d'entraînement.

**Paramètres:** Aucun

**Retour:** None

**Effets de bord:**
- Crée les dossiers `models/`, `saved_data/`, `plots/` si nécessaire
- Sauvegarde automatiquement tous les modèles, données et graphiques
- Affiche les résultats dans la console

---

### `data_utils.py` - Utilitaires de données

#### `load_mnist_data()`
Charge les données MNIST depuis TensorFlow/Keras.

**Retour:** 
```python
tuple: ((X_train, y_train), (X_test, y_test))
```

**Exemple:**
```python
(X_train, y_train), (X_test, y_test) = load_mnist_data()
print(f"Forme des données d'entraînement: {X_train.shape}")
```

#### `preprocess_data(X_train, X_test, y_train, y_test, normalize=True, flatten=True, use_pca=False, n_components=None)`
Prépare les données pour l'entraînement.

**Paramètres:**
- `X_train, X_test` (array): Images d'entraînement et de test
- `y_train, y_test` (array): Labels d'entraînement et de test
- `normalize` (bool): Si True, normalise les données avec StandardScaler
- `flatten` (bool): Si True, aplatit les images en vecteurs 1D
- `use_pca` (bool): Si True, applique PCA pour réduire la dimensionnalité
- `n_components` (int): Nombre de composantes pour PCA

**Retour:**
```python
tuple: (X_train_processed, X_test_processed, y_train, y_test, scaler, pca)
```

**Exemple:**
```python
X_train_proc, X_test_proc, y_train, y_test, scaler, pca = preprocess_data(
    X_train, X_test, y_train, y_test,
    normalize=True,
    flatten=True,
    use_pca=False
)
```

#### `visualize_data(X, y, n_samples=16, title="Échantillons de données", save_dir="plots", save_plot=True)`
Visualise des échantillons des données MNIST.

**Paramètres:**
- `X` (array): Images (peuvent être aplaties ou non)
- `y` (array): Labels correspondants
- `n_samples` (int): Nombre d'échantillons à afficher
- `title` (str): Titre du graphique
- `save_dir` (str): Répertoire de sauvegarde
- `save_plot` (bool): Si True, sauvegarde le graphique en PNG

**Retour:** None

**Exemple:**
```python
visualize_data(X_train, y_train, title="Échantillons d'entraînement MNIST")
```

#### `get_class_distribution(y)`
Affiche la distribution des classes.

**Paramètres:**
- `y` (array): Labels

**Retour:**
```python
dict: Distribution des classes {classe: nombre_échantillons}
```

---

### `model_utils.py` - Utilitaires des modèles

#### `create_sklearn_models()`
Crée une collection de modèles scikit-learn pour comparaison.

**Retour:**
```python
dict: {'Logistic Regression': LogisticRegression, 'Random Forest': RandomForestClassifier, 'SVM': SVC}
```

#### `create_tensorflow_model(input_shape, num_classes=10)`
Crée un modèle de réseau de neurones avec TensorFlow/Keras.

**Paramètres:**
- `input_shape` (int): Forme des données d'entrée
- `num_classes` (int): Nombre de classes (10 pour MNIST)

**Retour:**
```python
tf.keras.Model: Modèle compilé
```

**Architecture du modèle:**
- Couche 1: 128 neurones + Dropout (0.3)
- Couche 2: 64 neurones + Dropout (0.3)
- Couche 3: 32 neurones
- Couche de sortie: 10 neurones (softmax)

#### `train_sklearn_models(models, X_train, y_train, X_test, y_test)`
Entraîne les modèles scikit-learn et retourne les résultats.

**Paramètres:**
- `models` (dict): Dictionnaire des modèles
- `X_train, y_train` (array): Données d'entraînement
- `X_test, y_test` (array): Données de test

**Retour:**
```python
dict: {'nom_modèle': {'model': modèle, 'y_pred': prédictions, 'accuracy': accuracy}}
```

#### `train_tensorflow_model(model, X_train, y_train, X_test, y_test, epochs=10, batch_size=32, validation_split=0.1)`
Entraîne le modèle TensorFlow.

**Paramètres:**
- `model` (tf.keras.Model): Modèle TensorFlow
- `X_train, y_train` (array): Données d'entraînement
- `X_test, y_test` (array): Données de test
- `epochs` (int): Nombre d'époques
- `batch_size` (int): Taille des batches
- `validation_split` (float): Proportion des données pour validation

**Retour:**
```python
tuple: (history, y_pred, test_accuracy, y_pred_proba)
```

#### `plot_training_history(history, save_dir="plots", save_plot=True)`
Affiche l'historique d'entraînement du modèle TensorFlow.

**Paramètres:**
- `history` (keras.History): Historique d'entraînement de Keras
- `save_dir` (str): Répertoire de sauvegarde
- `save_plot` (bool): Si True, sauvegarde le graphique

**Retour:** None

#### `plot_confusion_matrix(y_true, y_pred, model_name, class_names=None, save_dir="plots", save_plot=True)`
Affiche la matrice de confusion.

**Paramètres:**
- `y_true` (array): Vraies étiquettes
- `y_pred` (array): Prédictions
- `model_name` (str): Nom du modèle
- `class_names` (list): Noms des classes
- `save_dir` (str): Répertoire de sauvegarde
- `save_plot` (bool): Si True, sauvegarde le graphique

**Retour:** None

#### `compare_models(results_dict, tf_accuracy=None, save_dir="plots", save_plot=True)`
Compare les performances de tous les modèles.

**Paramètres:**
- `results_dict` (dict): Résultats des modèles scikit-learn
- `tf_accuracy` (float): Accuracy du modèle TensorFlow
- `save_dir` (str): Répertoire de sauvegarde
- `save_plot` (bool): Si True, sauvegarde le graphique

**Retour:** None

#### `visualize_predictions(X_test, y_test, y_pred, model_name, n_samples=16, save_dir="plots", save_plot=True)`
Visualise des prédictions avec les vraies étiquettes.

**Paramètres:**
- `X_test` (array): Images de test
- `y_test` (array): Vraies étiquettes
- `y_pred` (array): Prédictions
- `model_name` (str): Nom du modèle
- `n_samples` (int): Nombre d'échantillons à afficher
- `save_dir` (str): Répertoire de sauvegarde
- `save_plot` (bool): Si True, sauvegarde le graphique

**Retour:** None

---

## 💾 Fonctions de sauvegarde

### Sauvegarde des modèles

#### `save_sklearn_models(models_results, save_dir="models")`
Sauvegarde tous les modèles scikit-learn entraînés.

**Paramètres:**
- `models_results` (dict): Dictionnaire des résultats des modèles
- `save_dir` (str): Répertoire de sauvegarde

**Retour:** None

**Format de fichier:** `.pkl`

#### `save_tensorflow_model(model, save_dir="models", model_name="tensorflow_model")`
Sauvegarde le modèle TensorFlow.

**Paramètres:**
- `model` (tf.keras.Model): Modèle TensorFlow à sauvegarder
- `save_dir` (str): Répertoire de sauvegarde
- `model_name` (str): Nom du modèle

**Retour:** None

**Formats de fichier:** `.keras` et `.h5`

### Sauvegarde des données

#### `save_test_data(X_test, y_test, save_dir="saved_data")`
Sauvegarde les données de test pour réutilisation.

**Paramètres:**
- `X_test` (array): Données de test
- `y_test` (array): Étiquettes de test
- `save_dir` (str): Répertoire de sauvegarde

**Retour:** None

**Format de fichier:** `.npy`

#### `save_preprocessing_objects(scaler, pca, save_dir="saved_data")`
Sauvegarde les objets de préprocessing (StandardScaler, PCA).

**Paramètres:**
- `scaler` (StandardScaler): Objet StandardScaler
- `pca` (PCA): Objet PCA
- `save_dir` (str): Répertoire de sauvegarde

**Retour:** None

**Format de fichier:** `.pkl`

---

## 🔄 Fonctions de chargement

#### `load_sklearn_model(filepath)`
Charge un modèle scikit-learn sauvegardé.

**Paramètres:**
- `filepath` (str): Chemin vers le fichier du modèle

**Retour:**
```python
sklearn_model: Modèle chargé
```

#### `load_tensorflow_model(filepath)`
Charge un modèle TensorFlow sauvegardé.

**Paramètres:**
- `filepath` (str): Chemin vers le fichier du modèle (.keras ou .h5)

**Retour:**
```python
tf.keras.Model: Modèle TensorFlow chargé
```

#### `load_test_data(save_dir="saved_data", timestamp=None)`
Charge les données de test sauvegardées.

**Paramètres:**
- `save_dir` (str): Répertoire de sauvegarde
- `timestamp` (str): Timestamp spécifique (optionnel)

**Retour:**
```python
tuple: (X_test, y_test)
```

---

## 📊 Fonctions utilitaires

#### `list_saved_models(save_dir="models")`
Liste tous les modèles sauvegardés.

**Paramètres:**
- `save_dir` (str): Répertoire de sauvegarde

**Retour:**
```python
list: Liste des fichiers de modèles
```

#### `list_saved_data(save_dir="saved_data")`
Liste toutes les données sauvegardées.

**Paramètres:**
- `save_dir` (str): Répertoire de sauvegarde

**Retour:**
```python
list: Liste des fichiers de données
```

#### `list_saved_plots(plots_dir="plots")`
Liste tous les graphiques sauvegardés.

**Paramètres:**
- `plots_dir` (str): Répertoire des graphiques

**Retour:**
```python
list: Liste des fichiers de graphiques
```

---

## 🎯 Exemples d'utilisation

### Entraînement complet
```python
from main import main

# Lance l'entraînement complet avec sauvegarde automatique
main()
```

### Utilisation personnalisée
```python
from data_utils import load_mnist_data, preprocess_data
from model_utils import create_sklearn_models, train_sklearn_models

# Charger les données
(X_train, y_train), (X_test, y_test) = load_mnist_data()

# Préprocesser
X_train_proc, X_test_proc, y_train, y_test, scaler, pca = preprocess_data(
    X_train, X_test, y_train, y_test
)

# Créer et entraîner les modèles
models = create_sklearn_models()
results = train_sklearn_models(models, X_train_proc, y_train, X_test_proc, y_test)

# Afficher les résultats
for name, result in results.items():
    print(f"{name}: {result['accuracy']:.4f}")
```

### Chargement de modèles sauvegardés
```python
from model_utils import load_sklearn_model, load_test_data
import numpy as np

# Charger un modèle
model = load_sklearn_model("models/Random_Forest_20251023_135202.pkl")

# Charger les données de test
X_test, y_test = load_test_data()

# Faire des prédictions
predictions = model.predict(X_test)
accuracy = np.mean(predictions == y_test)
print(f"Accuracy: {accuracy:.4f}")
```

---

## 📁 Structure des fichiers générés

```
projet/
├── models/                    # Modèles sauvegardés
│   ├── Logistic_Regression_*.pkl
│   ├── Random_Forest_*.pkl
│   ├── SVM_*.pkl
│   ├── tensorflow_model_*.keras
│   └── tensorflow_model_*.h5
├── saved_data/               # Données et objets
│   ├── X_test_*.npy
│   ├── y_test_*.npy
│   ├── scaler_*.pkl
│   ├── pca_*.pkl
│   └── results_summary_*.txt
└── plots/                    # Graphiques PNG
    ├── data_samples_*.png
    ├── training_history_*.png
    ├── models_comparison_*.png
    ├── confusion_matrix_*.png
    └── predictions_*.png
```

---

## ⚠️ Notes importantes

1. **Timestamps**: Tous les fichiers sauvegardés contiennent un timestamp pour éviter les conflits
2. **Résolution des graphiques**: Les PNG sont sauvegardés en 300 DPI pour une qualité optimale
3. **Compatibilité**: Les modèles TensorFlow sont sauvegardés en deux formats (.keras et .h5)
4. **Performance**: Utilisez `use_sample=True` pour des tests rapides avec un sous-ensemble des données
5. **Mémoire**: Les modèles SVM peuvent être volumineux sur de gros datasets

---

## 🔧 Configuration

Les paramètres peuvent être modifiés dans `main.py`:

```python
# Utiliser un échantillon réduit pour des tests rapides
use_sample = True  # False pour utiliser toutes les données

# Activer PCA pour réduire la dimensionnalité
use_pca = False  # True pour activer PCA

# Paramètres d'entraînement TensorFlow
epochs = 20
batch_size = 32
```
