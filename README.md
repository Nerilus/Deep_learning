# 🔢 Projet de Reconnaissance de Chiffres Manuscrits

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10+-orange.svg)](https://tensorflow.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.1+-green.svg)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Ce projet implémente plusieurs modèles de machine learning pour la reconnaissance de chiffres manuscrits en utilisant le dataset MNIST. Il compare les performances de différents algorithmes de scikit-learn et un réseau de neurones TensorFlow avec un système complet de sauvegarde automatique et de visualisation.

## 📚 Documentation

- **[🚀 Guide d'utilisation](GUIDE_UTILISATION.md)** - Guide étape par étape pour commencer
- **[📖 Documentation API](API_DOCUMENTATION.md)** - Documentation complète de toutes les fonctions
- **[📝 Changelog](CHANGELOG.md)** - Historique des modifications et versions

## 🎯 Fonctionnalités principales

- ✅ **4 modèles de machine learning** (Logistic Regression, Random Forest, SVM, TensorFlow)
- ✅ **Sauvegarde automatique** de tous les modèles, données et graphiques
- ✅ **Visualisations complètes** avec graphiques PNG haute résolution
- ✅ **Pipeline complet** de charement → préprocessing → entraînement → évaluation
- ✅ **Interface de chargement** pour réutiliser les modèles sauvegardés
- ✅ **Documentation exhaustive** avec exemples d'utilisation

## 🎯 Objectifs

- Comparer différents modèles de machine learning sur le dataset MNIST
- Implémenter des modèles avec scikit-learn (Logistic Regression, Random Forest, SVM)
- Créer un réseau de neurones avec TensorFlow/Keras
- Visualiser les résultats et analyser les performances

## 📦 Installation

1. **Cloner le projet** (si applicable) ou télécharger les fichiers
2. **Installer les dépendances** :
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Utilisation

### Exécution simple
```bash
python main.py
```

### Chargement des modèles sauvegardés
```bash
python load_models.py
```

### Structure du projet
```
.
├── 📁 Code principal
│   ├── main.py              # Script principal d'entraînement
│   ├── data_utils.py        # Utilitaires pour les données MNIST
│   ├── model_utils.py       # Utilitaires pour les modèles et visualisations
│   ├── load_models.py       # Script pour charger les modèles sauvegardés
│   └── config.py            # Configuration centralisée
├── 📁 Documentation
│   ├── README.md            # Documentation principale
│   ├── API_DOCUMENTATION.md # Documentation API complète
│   ├── GUIDE_UTILISATION.md # Guide d'utilisation étape par étape
│   └── CHANGELOG.md         # Historique des modifications
├── 📁 Configuration
│   └── requirements.txt     # Dépendances Python
├── 📁 Données générées
│   ├── models/              # Modèles sauvegardés (.pkl, .keras, .h5)
│   ├── saved_data/          # Données et objets de préprocessing
│   └── plots/               # Graphiques PNG haute résolution
└── 📁 Données MNIST
    └── (téléchargées automatiquement)
```

## 📊 Modèles implémentés

### Scikit-learn
- **Logistic Regression** : Modèle linéaire pour la classification multiclasse
- **Random Forest** : Ensemble d'arbres de décision
- **SVM (Support Vector Machine)** : Machine à vecteurs de support avec noyau RBF

### TensorFlow/Keras
- **Réseau de neurones** : Architecture feedforward avec 3 couches cachées
  - Couche 1: 128 neurones + Dropout (0.3)
  - Couche 2: 64 neurones + Dropout (0.3)
  - Couche 3: 32 neurones
  - Couche de sortie: 10 neurones (softmax)

## 🔧 Fonctionnalités

### Préprocessing des données
- Normalisation avec StandardScaler
- Possibilité d'utiliser PCA pour réduire la dimensionnalité
- Création d'échantillons plus petits pour des tests rapides

### Visualisations
- Échantillons des données MNIST
- Historique d'entraînement (loss et accuracy)
- Matrices de confusion
- Comparaison des performances des modèles
- Visualisation des prédictions (correctes/incorrectes)

### Métriques d'évaluation
- Accuracy
- Rapport de classification détaillé
- Matrices de confusion

### 💾 Sauvegarde et chargement
- **Sauvegarde automatique** des modèles entraînés (scikit-learn et TensorFlow)
- **Sauvegarde des données de test** pour réutilisation
- **Sauvegarde des objets de préprocessing** (StandardScaler, PCA)
- **Résumé des résultats** sauvegardé en fichier texte
- **Sauvegarde automatique des graphiques** en format PNG haute résolution
- **Chargement des modèles** pour prédictions futures
- **Test des modèles chargés** avec le script `load_models.py`

## ⚙️ Configuration

Vous pouvez modifier les paramètres dans `main.py` :

```python
# Utiliser un échantillon réduit pour des tests rapides
use_sample = True  # False pour utiliser toutes les données

# Activer PCA pour réduire la dimensionnalité
use_pca = False  # True pour activer PCA

# Paramètres d'entraînement TensorFlow
epochs = 20
batch_size = 32
```

## 📈 Résultats attendus

Typiquement, vous devriez obtenir des performances dans cet ordre :
1. **TensorFlow** : ~97-98% d'accuracy
2. **Random Forest** : ~96-97% d'accuracy
3. **SVM** : ~95-96% d'accuracy
4. **Logistic Regression** : ~91-93% d'accuracy

*Note : Les performances exactes peuvent varier selon la configuration et l'échantillon utilisé.*

## 🛠️ Dépendances

- `tensorflow>=2.10.0`
- `scikit-learn>=1.1.0`
- `numpy>=1.21.0`
- `matplotlib>=3.5.0`
- `pandas>=1.4.0`
- `seaborn>=0.11.0`
- `jupyter>=1.0.0`

## 📝 Notes importantes

- Le dataset MNIST sera téléchargé automatiquement lors du premier lancement
- Pour des tests rapides, l'option `use_sample=True` utilise un sous-ensemble des données
- Les visualisations nécessitent un environnement graphique (évitez les environnements sans affichage)
- Le projet utilise des warnings supprimés pour une sortie plus propre
- **Les modèles et données sont automatiquement sauvegardés** dans les dossiers `models/` et `saved_data/`
- **Tous les graphiques sont automatiquement sauvegardés** dans le dossier `plots/` en format PNG haute résolution
- Chaque sauvegarde est timestampée pour éviter les conflits
- Utilisez `load_models.py` pour charger et tester les modèles sauvegardés

## 🔍 Personnalisation

### Ajouter de nouveaux modèles
Vous pouvez facilement ajouter d'autres modèles scikit-learn dans `model_utils.py` :

```python
def create_sklearn_models():
    models = {
        # Modèles existants...
        'Nouveau Modèle': NouveauModele(parametres)
    }
    return models
```

### Modifier l'architecture TensorFlow
Dans `model_utils.py`, fonction `create_tensorflow_model()` :

```python
model = keras.Sequential([
    keras.layers.Dense(256, activation='relu', input_shape=(input_shape,)),
    keras.layers.Dropout(0.4),
    # Ajouter plus de couches...
    keras.layers.Dense(num_classes, activation='softmax')
])
```

## 📚 Ressources

- [Dataset MNIST](http://yann.lecun.com/exdb/mnist/)
- [Documentation TensorFlow](https://www.tensorflow.org/)
- [Documentation scikit-learn](https://scikit-learn.org/)
- [Keras Documentation](https://keras.io/)

## 🤝 Contribution

Les contributions sont les bienvenues ! N'hésitez pas à :
- Ajouter de nouveaux modèles
- Améliorer les visualisations
- Optimiser les performances
- Corriger les bugs

## 📄 Licence

Ce projet est fourni à des fins éducatives et de recherche.

## 🤝 Contribution

Les contributions sont les bienvenues ! N'hésitez pas à :
- Ajouter de nouveaux modèles
- Améliorer les visualisations
- Optimiser les performances
- Corriger les bugs
- Améliorer la documentation

## 📊 Résultats typiques

Avec la configuration par défaut, vous pouvez vous attendre à ces performances :

| Modèle | Accuracy | Temps d'entraînement |
|--------|----------|---------------------|
| Random Forest | ~94-95% | ~30 secondes |
| SVM | ~92-94% | ~2 minutes |
| TensorFlow | ~91-93% | ~1 minute |
| Logistic Regression | ~88-91% | ~10 secondes |

## 🏆 Meilleures pratiques

- Utilisez `use_sample=True` pour des tests rapides
- Les graphiques sont automatiquement sauvegardés en PNG haute résolution
- Chaque fichier contient un timestamp pour éviter les conflits
- Consultez la documentation API pour des utilisations avancées

---

**Développé avec ❤️ pour l'apprentissage du machine learning**
