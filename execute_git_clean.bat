@echo off
echo ============================================================
echo NETTOYAGE COMPLET DU REPOSITORY GIT
echo ============================================================

echo.
echo 1. Suppression de l'historique Git...
if exist .git (
    rmdir /s /q .git
    echo [OK] Dossier .git supprime
) else (
    echo [INFO] Dossier .git n'existe pas
)

echo.
echo 2. Initialisation d'un nouveau repository...
git init
echo [OK] Nouveau repository initialise

echo.
echo 3. Ajout des fichiers legers...
git add main.py
git add optimize_models_complete.py
git add load_models.py
git add config_paths.py
git add config.py
git add data_utils.py
git add model_utils.py
git add requirements.txt
git add README.md
git add DOCUMENTATION_COMPLETE_PROJET.md
git add DEPLOYMENT_GUIDE.md
git add RESUME_FINAL_ETAPES.md
git add RESUME_TESTS_RECONNAISSANCE.md
git add SOLUTION_GITHUB_FINALE.md
git add .gitignore
git add dataset/
git add models/
git add plots/
git add examples/
echo [OK] Fichiers legers ajoutes

echo.
echo 4. Premier commit...
git commit -m "Initial commit - Clean repository without large files"
echo [OK] Premier commit cree

echo.
echo 5. Configuration du remote...
git remote add origin https://github.com/Nerilus/Deep_learning.git
echo [OK] Remote configure

echo.
echo 6. Renommage de la branche principale...
git branch -M main
echo [OK] Branche renommee en main

echo.
echo ============================================================
echo REPOSITORY NETTOYE AVEC SUCCES!
echo ============================================================
echo.
echo Prochaines etapes:
echo 1. git push -u origin main
echo 2. Verifier sur GitHub
echo.
echo Le repository est maintenant completement propre!
pause
