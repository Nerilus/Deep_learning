@echo off
REM Script Windows pour lancer l'entraînement dans Docker

echo ==========================================
echo Lancement de l'entraînement dans Docker
echo ==========================================

REM Vérifier si le conteneur existe déjà
docker ps -a -q -f name=digit-recognition-app >nul 2>&1
if %errorlevel% == 0 (
    echo [INFO] Conteneur existant trouvé
    docker-compose down
)

echo [INFO] Lancement de l'entraînement...
REM Lancer l'entraînement dans un nouveau conteneur
docker-compose run --rm digit-recognition-api python retrain_models.py %*

echo.
echo ==========================================
echo Entraînement terminé !
echo ==========================================
echo Les modèles sont sauvegardés dans ./models/

pause

