#!/bin/bash
# Script pour lancer l'entraînement dans Docker

echo "=========================================="
echo "Lancement de l'entraînement dans Docker"
echo "=========================================="

# Vérifier si le conteneur existe déjà
if [ "$(docker ps -a -q -f name=digit-recognition-app)" ]; then
    echo "[INFO] Conteneur existant trouvé"
    
    # Arrêter le conteneur s'il est en cours d'exécution
    docker-compose down
    
    echo "[INFO] Lancement de l'entraînement..."
    # Lancer l'entraînement dans un nouveau conteneur
    docker-compose run --rm digit-recognition-api python retrain_models.py "$@"
else
    echo "[INFO] Création et lancement du conteneur pour l'entraînement..."
    # Construire et lancer l'entraînement
    docker-compose run --rm digit-recognition-api python retrain_models.py "$@"
fi

echo ""
echo "=========================================="
echo "Entraînement terminé !"
echo "=========================================="
echo "Les modèles sont sauvegardés dans ./models/"

