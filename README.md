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

### Sauvegarder des échantillons PNG pour le serveur web

Chaque ré-entraînement via `retrain_models.py` exporte automatiquement quelques images par classe (`samples/0/sample_1.png`, etc.).  
Le nombre d'échantillons peut être ajusté :

```bash
python retrain_models.py --models tensorflow --samples-per-class 8 --sample-scale 10
```

`--sample-scale` agrandit les images (10 ⇒ 280×280) pour une lecture confortable.  
Les fichiers sont créés côté hôte (hors volume Docker) afin d’être accessibles directement par l’interface web.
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

### 🧠 Le Cerveau TensorFlow (CNN)

Notre modèle TensorFlow a été amélioré avec une vision "CNN" (Convolutional Neural Network). Voici comment il fonctionne (expliqué simplement) :

1. **Les Filtres (`filters: [8, 16]`) - Les "Carnets de Détective"**
   C'est le nombre de caractéristiques que le robot cherche.
   - **8 filtres** (au début) : Il cherche des choses simples (un trait vertical |, un coin, une courbe).
   - **16 filtres** (ensuite) : Il combine ces indices pour trouver des formes complexes (une boucle de "8", un croisement de "4").
   *Plus on a de filtres, plus le robot comprend des formes compliquées.*

2. **La Taille du Noyau (`kernel_size: [3, 3]`) - La "Loupe"**
   C'est la taille de la petite fenêtre qu'il déplace sur l'image pour l'analyser.
   - **[3, 3]** signifie qu'il regarde un carré de **3 pixels sur 3** à la fois.
   - C'est la taille idéale : assez petit pour voir les détails fins, mais assez grand pour ne pas perdre la vue d'ensemble.

### 📝 Logs de Validation du Modèle CNN

Voici la preuve que notre modèle TensorFlow utilise bien la nouvelle architecture CNN avec les hyperparamètres personnalisés :

```log
============================================================
ENTRAINEMENT: TENSORFLOW
============================================================
[INFO] Hyperparamètres utilisés: {
    'filters': [8, 16], 
    'kernel_size': [3, 3], 
    'pool_size': [2, 2], 
    'dense_units': 100, 
    'dropout_rate': 0.5, 
    'activation': 'relu', 
    'output_activation': 'softmax', 
    'optimizer': 'adam', 
    'loss': 'sparse_categorical_crossentropy', 
    'metrics': ['accuracy'], 
    'epochs': 100, 
    'batch_size': 128, 
    'validation_split': 0.2
}
[OK] Accuracy: 0.9620
[OK] Dossier cree/verifie: /app/dataset
[OK] Dossier cree/verifie: /app/models
[OK] Dossier cree/verifie: /app/plots
[OK] Modèle sauvegardé: /app/models/tensorflow_retrained_20251127_112255.keras
[OK] Métadonnées sauvegardées: /app/models/tensorflow_retrained_20251127_112255_metadata.json
```

### 📐 Résumé de l'Architecture (model.summary)

```log
==================================================
ARCHITECTURE DETAILLEE DU MODELE (RESUME)
==================================================
Model: "sequential"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ reshape (Reshape)               │ (None, 28, 28, 1)      │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d (Conv2D)                 │ (None, 26, 26, 8)      │            80 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d (MaxPooling2D)    │ (None, 13, 13, 8)      │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_1 (Conv2D)               │ (None, 11, 11, 16)     │         1,168 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d_1 (MaxPooling2D)  │ (None, 5, 5, 16)       │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ flatten (Flatten)               │ (None, 400)            │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense (Dense)                   │ (None, 100)            │        40,100 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout (Dropout)               │ (None, 100)            │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_1 (Dense)                 │ (None, 10)             │         1,010 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 42,358 (165.46 KB)
 Trainable params: 42,358 (165.46 KB)
 Non-trainable params: 0 (0.00 B)
==================================================
```

### ⚙️ Paramètres par défaut et implantation dans le code

#### 1. Dans `retrain_models.py` : configuration TensorFlow

```python
"tensorflow": {
    "filters": [8, 16],
    "kernel_size": [3, 3],
    "pool_size": [2, 2],
    "dense_units": 100,
    "dropout_rate": 0.5,
    "activation": "relu",
    "output_activation": "softmax",
    ...
}
```

- `filters` : deux couches Conv2D, avec 8 puis 16 filtres.
- `kernel_size` : chaque filtre est une loupe 3×3.
- `pool_size` : les “zoom arrière” MaxPooling se font en 2×2.
- `dense_units` : 100 neurones dans la couche fully connected.
- `dropout_rate` : coupe 50% des neurones pendant l’entraînement pour éviter le surapprentissage.
- `activation` : ReLU pour les convolutions/denses intermédiaires.
- `output_activation` : Softmax pour obtenir une probabilité par chiffre.

Ces valeurs sont passées au handler TensorFlow pendant l’entraînement.

#### 2. Dans `model_handlers/tensorflow_handler.py` : architecture concrète

```python
model.add(tf.keras.layers.InputLayer(input_shape=(input_shape,)))
model.add(tf.keras.layers.Reshape((28, 28, 1)))

model.add(tf.keras.layers.Conv2D(
    filters=config["filters"][0],
    kernel_size=config["kernel_size"],
    activation=config["activation"],
    padding='valid'
))
model.add(tf.keras.layers.MaxPooling2D(pool_size=config["pool_size"]))

if len(config["filters"]) > 1:
    model.add(tf.keras.layers.Conv2D(
        filters=config["filters"][1],
        kernel_size=config["kernel_size"],
        activation=config["activation"],
        padding='valid'
    ))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=config["pool_size"]))

model.add(tf.keras.layers.Flatten())
model.add(tf.keras.layers.Dense(config["dense_units"], activation=config["activation"]))
model.add(tf.keras.layers.Dropout(config["dropout_rate"]))
model.add(tf.keras.layers.Dense(num_classes, activation=config["output_activation"]))
```

**Traduction :**
- `Reshape` : le vecteur 784 redevient une image `(28, 28, 1)`.
- `Conv2D (8 filtres)` : détecte les traits simples (padding valid → 26×26).
- `MaxPooling` : zoom arrière → 13×13.
- `Conv2D (16 filtres)` : détecte des formes plus complexes, sortie 11×11×16.
- `MaxPooling` : nouveau zoom → 5×5×16.
- `Flatten` : conversion en 400 valeurs.
- `Dense(100)` : prise de décision.
- `Dropout(0.5)` : évite l’apprentissage par cœur.
- `Dense(10, softmax)` : probabilité pour chaque chiffre.

#### Résumé intégré

| Paramètre (`retrain_models.py`) | Effet dans `tensorflow_handler.py` |
|---------------------------------|------------------------------------|
| `"filters": [8, 16]`            | Conv2D avec 8 filtres puis 16 filtres |
| `"kernel_size": [3, 3]`         | Fenêtre 3×3 pour chaque filtre |
| `"activation": "relu"`          | Activation des couches Conv et Dense |
| `"output_activation": "softmax"`| Probabilité finale (0 à 9) |
| `padding = 'valid'` (handler)   | L’image rétrécit : 28→26→13→11→5 |
| `"pool_size": [2, 2]`           | MaxPooling 2×2 (zoom arrière) |
| `"dense_units": 100`            | Couche fully connected |
| `"dropout_rate": 0.5`           | Dropout après la couche Dense |

Ton code prend ces hyperparamètres, les injecte dans le handler TensorFlow, et construit un CNN cohérent et lisible.
Le réseau voit l’image en 2D,
Il cherche d’abord des traits simples, puis des formes,
Il résume les infos pour ne pas tout retenir bêtement,
Il prend une décision finale parmi 10 chiffres.


L’histoire du modèle
On prend une image de chiffre (28×28 pixels en noir et blanc).
On la remet en forme 2D (comme le robot aimerait la voir).
On applique deux filtres de convolution :
Le premier (8 filtres) repère les traits simples.
Le deuxième (16 filtres) repère des formes un peu plus complexes.
On fait deux “zoom arrière” (MaxPooling) pour retenir l’essentiel et alléger la mémoire.
On aplatit toute l’image pour la transformer en 400 nombres.
On passe dans une couche dense de 100 neurones, puis une couche finale de 10 neurones (une par chiffre).
Dropout coupe aléatoirement des neurones pendant l’entraînement pour éviter que le modèle triche (apprenne par cœ