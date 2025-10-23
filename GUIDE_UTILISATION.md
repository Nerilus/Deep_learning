# Guide d'utilisation - Projet MNIST

## 🚀 Démarrage rapide

### 1. Installation des dépendances
```bash
pip install -r requirements.txt
```

### 2. Lancement de l'entraînement
```bash
python main.py
```

### 3. Chargement des modèles sauvegardés
```bash
python load_models.py
```

## 📋 Guide étape par étape

### Étape 1: Premier lancement
Lors du premier lancement, le script va :
1. ✅ Télécharger automatiquement le dataset MNIST
2. ✅ Créer les dossiers nécessaires (`models/`, `saved_data/`, `plots/`)
3. ✅ Afficher des échantillons des données
4. ✅ Entraîner tous les modèles
5. ✅ Sauvegarder automatiquement tous les résultats

### Étape 2: Analyse des résultats
Après l'entraînement, vous trouverez :

#### 📊 Graphiques sauvegardés dans `plots/`
- **`data_samples_*.png`** - Échantillons des données MNIST
- **`training_history_*.png`** - Courbes d'apprentissage du modèle TensorFlow
- **`models_comparison_*.png`** - Comparaison des performances
- **`confusion_matrix_*.png`** - Matrices de confusion pour chaque modèle
- **`predictions_*.png`** - Visualisation des prédictions

#### 🤖 Modèles sauvegardés dans `models/`
- **`Logistic_Regression_*.pkl`** - Modèle de régression logistique
- **`Random_Forest_*.pkl`** - Modèle de forêt aléatoire
- **`SVM_*.pkl`** - Modèle SVM
- **`tensorflow_model_*.keras`** - Modèle TensorFlow (format moderne)
- **`tensorflow_model_*.h5`** - Modèle TensorFlow (format legacy)

#### 📁 Données sauvegardées dans `saved_data/`
- **`X_test_*.npy`** - Données de test
- **`y_test_*.npy`** - Étiquettes de test
- **`scaler_*.pkl`** - Objet de normalisation
- **`pca_*.pkl`** - Objet PCA (si utilisé)
- **`results_summary_*.txt`** - Résumé des performances

### Étape 3: Réutilisation des modèles
```bash
python load_models.py
```

Ce script vous permet de :
1. 📋 Lister tous les modèles disponibles
2. 🔄 Charger et tester les modèles sauvegardés
3. 🔍 Faire des prédictions sur de nouvelles données

## ⚙️ Configuration avancée

### Modifier les paramètres dans `main.py`

```python
# Ligne ~80-85
use_sample = True  # False pour utiliser toutes les données MNIST
use_pca = False    # True pour activer la réduction dimensionnelle
epochs = 20        # Nombre d'époques pour TensorFlow
batch_size = 32    # Taille des batches
```

### Personnaliser les modèles

#### Ajouter un nouveau modèle scikit-learn
Dans `model_utils.py`, fonction `create_sklearn_models()` :

```python
def create_sklearn_models():
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', random_state=42),
        'Nouveau Modèle': VotreNouveauModele(parametres)  # ← Ajouter ici
    }
    return models
```

#### Modifier l'architecture TensorFlow
Dans `model_utils.py`, fonction `create_tensorflow_model()` :

```python
def create_tensorflow_model(input_shape, num_classes=10):
    model = keras.Sequential([
        keras.layers.Dense(256, activation='relu', input_shape=(input_shape,)),  # ← Plus de neurones
        keras.layers.Dropout(0.4),  # ← Plus de dropout
        keras.layers.Dense(128, activation='relu'),  # ← Nouvelle couche
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    # ... reste du code
```

## 🎯 Cas d'usage

### 1. Test rapide
Pour des tests rapides, utilisez un échantillon réduit :
```python
use_sample = True  # Utilise 5000 échantillons d'entraînement
```

### 2. Entraînement complet
Pour l'entraînement sur toutes les données :
```python
use_sample = False  # Utilise les 60000 échantillons d'entraînement
```

### 3. Réduction dimensionnelle
Pour accélérer l'entraînement avec PCA :
```python
use_pca = True
n_components = 50  # Nombre de composantes principales
```

### 4. Comparaison de modèles
Le script compare automatiquement :
- **Logistic Regression** - Modèle linéaire simple
- **Random Forest** - Ensemble d'arbres de décision
- **SVM** - Machine à vecteurs de support
- **TensorFlow** - Réseau de neurones profond

## 📊 Interprétation des résultats

### Métriques importantes
- **Accuracy** : Pourcentage de prédictions correctes
- **Precision** : Exactitude des prédictions positives
- **Recall** : Capacité à trouver tous les cas positifs
- **F1-score** : Moyenne harmonique de precision et recall

### Graphiques clés
1. **Matrice de confusion** : Montre les erreurs par classe
2. **Courbes d'apprentissage** : Évolution de l'accuracy et de la loss
3. **Comparaison des modèles** : Performance relative de chaque modèle
4. **Prédictions visuelles** : Exemples de prédictions correctes/incorrectes

## 🔧 Dépannage

### Problèmes courants

#### 1. Erreur de mémoire
```bash
# Solution : Utiliser un échantillon réduit
use_sample = True
```

#### 2. Entraînement trop lent
```bash
# Solutions :
# - Réduire le nombre d'époques
epochs = 10

# - Utiliser PCA
use_pca = True

# - Réduire la taille des données
use_sample = True
```

#### 3. Graphiques non affichés
```bash
# Solution : Les graphiques sont automatiquement sauvegardés en PNG
# Vérifiez le dossier plots/
```

#### 4. Erreur de sauvegarde TensorFlow
```bash
# Solution : Le script sauvegarde automatiquement en deux formats
# .keras (recommandé) et .h5 (legacy)
```

## 📈 Optimisation des performances

### Pour de meilleures performances
1. **Augmenter les données** : `use_sample = False`
2. **Ajuster l'architecture** : Modifier le modèle TensorFlow
3. **Optimiser les hyperparamètres** : Tester différents paramètres
4. **Utiliser plus d'époques** : `epochs = 50` ou plus

### Pour des tests rapides
1. **Réduire les données** : `use_sample = True`
2. **Utiliser PCA** : `use_pca = True`
3. **Réduire les époques** : `epochs = 5`
4. **Modèles plus simples** : Enlever des couches du réseau

## 🔄 Workflow recommandé

### 1. Premier test
```bash
# Configuration rapide
use_sample = True
epochs = 5
python main.py
```

### 2. Test sur données complètes
```bash
# Configuration complète
use_sample = False
epochs = 20
python main.py
```

### 3. Optimisation
```bash
# Tester différentes configurations
# Modifier les paramètres dans main.py
# Comparer les résultats dans plots/
```

### 4. Déploiement
```bash
# Charger le meilleur modèle
python load_models.py
# Utiliser pour de nouvelles prédictions
```

## 📚 Ressources supplémentaires

- **Dataset MNIST** : http://yann.lecun.com/exdb/mnist/
- **Documentation TensorFlow** : https://www.tensorflow.org/
- **Documentation scikit-learn** : https://scikit-learn.org/
- **Guide des métriques** : Voir `API_DOCUMENTATION.md`

## 🆘 Support

Si vous rencontrez des problèmes :
1. Vérifiez que toutes les dépendances sont installées
2. Consultez la documentation API
3. Vérifiez les logs d'erreur dans la console
4. Assurez-vous d'avoir suffisamment d'espace disque pour les sauvegardes
