# 🐳 Guide Docker - Reconnaissance de Chiffres Manuscrits

Ce guide explique comment lancer l'application avec Docker et Docker Compose.

## 📋 Prérequis

- Docker installé ([Installation Docker](https://docs.docker.com/get-docker/))
- Docker Compose installé (généralement inclus avec Docker Desktop)

## 🚀 Démarrage rapide

### 1. Construire et lancer avec Docker Compose

```bash
docker-compose up --build
```

Cette commande va :
- Construire l'image Docker avec Python 3.11
- Installer toutes les dépendances
- Charger les modèles pré-entraînés
- Lancer le serveur FastAPI sur le port 8000

### 2. Accéder à l'application

Une fois le conteneur démarré, accédez à :

- **Interface Web** : http://localhost:8000
- **Documentation API** : http://localhost:8000/docs
- **Documentation alternative** : http://localhost:8000/redoc

### 3. Arrêter l'application

```bash
docker-compose down
```

## 📁 Structure des fichiers

```
.
├── Dockerfile              # Configuration Docker
├── docker-compose.yml     # Configuration Docker Compose
├── .dockerignore          # Fichiers à ignorer lors du build
├── requirements.txt       # Dépendances Python
├── api_server.py          # Serveur FastAPI
├── main.py                # Point d'entrée
├── static/                # Fichiers web statiques
│   ├── index.html
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
└── models/                # Modèles pré-entraînés
    ├── tensorflow_optimized.keras
    ├── logistic_regression_optimized.pkl
    ├── random_forest_optimized.pkl
    ├── svm_optimized.pkl
    └── scaler_optimized.pkl
```

## 🎯 Utilisation de l'interface web

1. **Ouvrir l'interface** : http://localhost:8000
2. **Télécharger une image** :
   - Cliquez sur la zone de téléchargement
   - Ou glissez-déposez une image
   - Formats supportés : JPG, PNG, etc.
3. **Choisir un modèle** : Sélectionnez le modèle à utiliser
4. **Analyser** : Cliquez sur "Analyser l'image"
5. **Voir les résultats** : Le chiffre prédit et les probabilités s'affichent

## 🔧 Commandes Docker utiles

### Construire l'image manuellement

```bash
docker build -t digit-recognition-app .
```

### Lancer le conteneur manuellement

```bash
docker run -p 8000:8000 digit-recognition-app
```

### Voir les logs

```bash
docker-compose logs -f
```

### Redémarrer le conteneur

```bash
docker-compose restart
```

### Reconstruire sans cache

```bash
docker-compose build --no-cache
docker-compose up
```

## 🐛 Dépannage

### Le port 8000 est déjà utilisé

Modifiez le port dans `docker-compose.yml` :

```yaml
ports:
  - "8001:8000"  # Utilisez le port 8001 au lieu de 8000
```

### Les modèles ne se chargent pas

Vérifiez que les fichiers de modèles sont présents dans le dossier `models/` :
- `tensorflow_optimized.keras`
- `logistic_regression_optimized.pkl`
- `random_forest_optimized.pkl`
- `svm_optimized.pkl`
- `scaler_optimized.pkl`

### Erreur de mémoire

Si vous rencontrez des erreurs de mémoire, augmentez la limite dans `docker-compose.yml` :

```yaml
services:
  digit-recognition-api:
    deploy:
      resources:
        limits:
          memory: 4G
```

## 📝 Notes

- Les modèles sont chargés au démarrage du serveur (pas de réentraînement)
- L'application traite automatiquement les images pour les convertir en format 28x28
- Les images sont traitées en temps réel sans être sauvegardées

## 🔗 API Endpoints

- `GET /` - Interface web
- `GET /health` - État de santé de l'API
- `POST /predict/image` - Prédire depuis une image uploadée
- `POST /predict` - Prédire depuis un tableau JSON (784 valeurs)
- `GET /docs` - Documentation Swagger
- `GET /redoc` - Documentation ReDoc

