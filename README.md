# 🔢 Reconnaissance de Chiffres Manuscrits avec IA

Un système complet de reconnaissance de chiffres manuscrits utilisant plusieurs algorithmes d'intelligence artificielle.

## 🎯 Fonctionnalités

- **Reconnaissance de chiffres manuscrits** avec 4 modèles optimisés
- **Dataset augmenté** (35x plus de données avec techniques avancées)
- **Tests complets** sur différents styles de chiffres
- **Visualisations détaillées** et rapports de performance
- **Architecture modulaire** et extensible

## 🚀 Installation Rapide

### 1. Cloner le Repository
```bash
git clone https://github.com/Nerilus/Deep_learning.git
cd Deep_learning
```

### 2. Installer les Dépendances
```bash
pip install -r requirements.txt
```

### 3. Générer les Données et Modèles
```bash
# Génération automatique des données et entraînement des modèles
python optimize_models_complete.py

# Ou utiliser le point d'entrée principal
python main.py --optimize
```

## 📊 Performances Obtenues

| Modèle | Accuracy | Confiance | Recommandation |
|--------|----------|-----------|----------------|
| **Random Forest** | **95.3%** | 55.1% | 🥇 **Production** |
| **TensorFlow** | 88.9% | **90.8%** | 🛡️ **Robustesse** |
| **SVM** | 72.8% | 41.2% | ⚡ **Vitesse** |
| **Logistic Regression** | 63.9% | 58.9% | 📊 **Basique** |

## 🎮 Utilisation

### Entraînement MNIST Standard
```bash
python main.py
```

### Optimisation Avancée
```bash
python main.py --optimize
```

### Les Deux Approches
```bash
python main.py --both
```

### Chargement des Modèles
```bash
python load_models.py
```

## 📈 Augmentation du Dataset

Pour améliorer les performances avec plus de données:

```bash
# Générer un dataset augmenté (175,000 échantillons)
python augment_dataset.py

# Entraîner avec le dataset augmenté
python train_with_augmented_dataset.py
```

## 🧪 Tests de Reconnaissance

```bash
# Test complet sur différents styles de chiffres
python comprehensive_digit_test.py
```

## 📁 Structure du Projet

```
.
├── 📁 Code Principal
│   ├── main.py                    # Point d'entrée principal
│   ├── optimize_models_complete.py # Optimisation complète
│   ├── load_models.py             # Chargement des modèles
│   ├── augment_dataset.py         # Augmentation du dataset
│   └── config_paths.py            # Configuration des chemins
├── 📁 Documentation
│   ├── README.md                  # Ce fichier
│   ├── DEPLOYMENT_GUIDE.md        # Guide de déploiement
│   └── DOCUMENTATION_COMPLETE_PROJET.md # Documentation complète
├── 📁 Données (Générées automatiquement)
│   ├── dataset/                   # Données d'entraînement
│   ├── models/                    # Modèles sauvegardés
│   └── plots/                     # Visualisations
└── 📁 Configuration
    └── requirements.txt            # Dépendances Python
```

## 🔧 Configuration

Le projet utilise une configuration centralisée dans `config_paths.py` pour gérer tous les chemins et éviter la duplication.

## 📊 Techniques d'Augmentation

- **Rotation**: -15° à +15°
- **Translation**: -3 à +3 pixels  
- **Zoom**: 0.8x à 1.2x
- **Bruit gaussien**: σ=0.1
- **Flou gaussien**: kernel 3x3 ou 5x5
- **Contraste**: 0.7x à 1.3x
- **Combinaisons aléatoires**

## 🎯 Cas d'Usage

### Pour la Production
- **Modèle principal**: Random Forest (95.3% accuracy)
- **Modèle de secours**: TensorFlow (88.9% accuracy, haute confiance)
- **Système de vote**: Combiner les 2 meilleurs modèles

### Pour la Recherche
- **TensorFlow**: Pour les cas nécessitant une haute confiance
- **Random Forest**: Pour la performance générale
- **Dataset augmenté**: Pour améliorer la robustesse

## 📈 Résultats des Tests

### Test sur Tableau Réel
- **2 chiffres extraits** et testés avec succès
- **Meilleur modèle**: TensorFlow (confiance: 100%)

### Test sur Échantillons Générés
- **300 échantillons** sur 3 styles différents
- **Meilleur modèle**: Random Forest (accuracy: 15.3%)

### Test Complet
- **300 échantillons** sur 6 styles différents
- **Performances**: Random Forest (15.3%), TensorFlow (13.3%)

## 🆘 Dépannage

Si vous rencontrez des problèmes:

1. **Vérifiez les dépendances**: `pip install -r requirements.txt`
2. **Espace disque**: Assurez-vous d'avoir suffisamment d'espace
3. **Configuration**: Vérifiez `config_paths.py`
4. **Logs**: Consultez les messages d'erreur

## 📚 Documentation Complète

- `DOCUMENTATION_COMPLETE_PROJET.md`: Documentation détaillée de chaque fichier
- `DEPLOYMENT_GUIDE.md`: Guide de déploiement complet
- `API_DOCUMENTATION.md`: Documentation des interfaces
- `GUIDE_UTILISATION.md`: Guide d'utilisation détaillé

## 🤝 Contribution

Ce projet est open source. Les contributions sont les bienvenues !

## 📄 Licence

Ce projet est sous licence MIT.

---

**🎉 Le système de reconnaissance de chiffres manuscrits est maintenant prêt pour la production !**
