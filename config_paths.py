"""
Configuration centralisée des chemins du projet
Gère tous les chemins et dossiers du projet

Ce fichier centralise tous les chemins du projet pour éviter la duplication
et faciliter la maintenance. Si on change la structure des dossiers, on modifie
seulement ici.

Pourquoi centraliser les chemins ?
- Évite la duplication : un seul endroit à modifier
- Cohérence : tous les modules utilisent les mêmes chemins
- Maintenance : changement de structure facile
- Alternative : Chemins en dur dans chaque fichier, mais moins maintenable
"""
# os : module standard Python pour les opérations sur le système de fichiers
# Utilisé pour construire les chemins de manière portable (Windows/Linux/Mac)
import os

# Dossiers principaux
# BASE_DIR : répertoire de base du projet (où se trouve ce fichier)
# os.path.dirname(__file__) : répertoire contenant ce fichier (config_paths.py)
# os.path.abspath(__file__) : chemin absolu de ce fichier
# Pourquoi __file__ ? Variable magique Python = nom du fichier actuel
# Pourquoi abspath ? Convertit en chemin absolu (indépendant du répertoire de travail)
# Alternative : os.getcwd() mais dépend du répertoire d'exécution (moins fiable)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# DATASET_DIR : dossier contenant les données d'entraînement
# os.path.join() : construit un chemin de manière portable (gère / et \ selon OS)
# Pourquoi join() ? Plus portable que concaténation manuelle (BASE_DIR + "/dataset")
# Alternative : f"{BASE_DIR}/dataset" mais moins portable (problème Windows)
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# MODELS_DIR : dossier contenant les modèles sauvegardés
# Même principe que DATASET_DIR
MODELS_DIR = os.path.join(BASE_DIR, "models")

# SAMPLES_DIR : dossier contenant les échantillons sauvegardés (PNG)
# Utilisé pour tester rapidement les modèles via l'interface web
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")

# PLOTS_DIR : dossier contenant les visualisations et graphiques
# Même principe que DATASET_DIR
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

# Chemins spécifiques pour les données
# TABLEAU_PATH : chemin vers l'image du tableau de nombres (si utilisé)
# Format PNG : format image standard, supporte transparence
TABLEAU_PATH = os.path.join(DATASET_DIR, "tableau-de-nombres.png")

# X_SPECIFIC_PATH : chemin vers les features sauvegardées (array numpy)
# Format .npy : format binaire NumPy, efficace pour arrays
# Pourquoi .npy ? Format natif NumPy, rapide à charger/sauver
# Alternative : .npz (compressé), .csv (texte), mais .npy est standard pour NumPy
X_SPECIFIC_PATH = os.path.join(DATASET_DIR, "X_specific.npy")

# Y_SPECIFIC_PATH : chemin vers les labels sauvegardés (array numpy)
# Même principe que X_SPECIFIC_PATH
Y_SPECIFIC_PATH = os.path.join(DATASET_DIR, "y_specific.npy")

# Chemins spécifiques pour les modèles
# LOGISTIC_REGRESSION_PATH : chemin vers le modèle de régression logistique optimisé
# Format .pkl : format pickle Python (sérialisation standard)
# Pourquoi "optimized" dans le nom ? Indique que c'est une version optimisée
# Alternative : Versioning (v1, v2), mais "optimized" est plus descriptif
LOGISTIC_REGRESSION_PATH = os.path.join(MODELS_DIR, "Logistic_Regression_optimized.pkl")

# RANDOM_FOREST_PATH : chemin vers le modèle Random Forest optimisé
# Même principe que LOGISTIC_REGRESSION_PATH
RANDOM_FOREST_PATH = os.path.join(MODELS_DIR, "Random_Forest_optimized.pkl")

# SVM_PATH : chemin vers le modèle SVM optimisé
# Même principe que LOGISTIC_REGRESSION_PATH
SVM_PATH = os.path.join(MODELS_DIR, "SVM_optimized.pkl")

# TENSORFLOW_PATH : chemin vers le modèle TensorFlow optimisé
# Format .keras : format moderne TensorFlow (remplace .h5)
# Pourquoi .keras ? Format standard TensorFlow 2.x, sauvegarde architecture + poids
# Alternative : .h5 (ancien format), .pb (protobuf), mais .keras est recommandé
TENSORFLOW_PATH = os.path.join(MODELS_DIR, "tensorflow_retrained_20251127_112255.keras")

# SCALER_PATH : chemin vers le StandardScaler sauvegardé
# Pourquoi sauvegarder le scaler ? Nécessaire pour normaliser les nouvelles données
# Le scaler doit être le même que celui utilisé à l'entraînement
# Format .pkl : même format que les modèles scikit-learn
SCALER_PATH = os.path.join(MODELS_DIR, "scaler_optimized.pkl")

# Chemins spécifiques pour les visualisations
# FONT_ANALYSIS_PATH : chemin vers l'analyse de police (si générée)
# Format PNG : format image standard, bon compromis qualité/taille
# Alternative : SVG (vectoriel, mais plus lourd), JPG (plus léger mais perte qualité)
FONT_ANALYSIS_PATH = os.path.join(PLOTS_DIR, "tableau_font_analysis.png")

# EXTRACTION_COMPARISON_PATH : chemin vers la comparaison d'extraction
# Même principe que FONT_ANALYSIS_PATH
EXTRACTION_COMPARISON_PATH = os.path.join(PLOTS_DIR, "extraction_comparison.png")

# OPTIMIZED_COMPARISON_PATH : chemin vers la comparaison des modèles optimisés
# Même principe que FONT_ANALYSIS_PATH
OPTIMIZED_COMPARISON_PATH = os.path.join(PLOTS_DIR, "optimized_comparison.png")

# TENSORFLOW_HISTORY_PATH : chemin vers le graphique d'historique TensorFlow
# Contient les courbes d'accuracy et loss pendant l'entraînement
# Même principe que FONT_ANALYSIS_PATH
TENSORFLOW_HISTORY_PATH = os.path.join(PLOTS_DIR, "tensorflow_optimized_history.png")

def ensure_directories():
    """
    Créer tous les dossiers nécessaires
    
    Cette fonction s'assure que tous les dossiers existent avant utilisation.
    Utile au démarrage du projet pour éviter les erreurs "dossier introuvable".
    
    Pourquoi cette fonction ?
    - Évite les erreurs si les dossiers n'existent pas
    - Centralisée : un seul endroit pour créer tous les dossiers
    - Alternative : Créer manuellement, mais moins pratique
    """
    # Liste des dossiers à créer
    # Pourquoi liste ? Permet d'itérer facilement
    directories = [DATASET_DIR, MODELS_DIR, PLOTS_DIR, SAMPLES_DIR]
    
    # Itère sur chaque dossier
    for directory in directories:
        # os.makedirs() : crée le dossier (et les parents si nécessaire)
        # exist_ok=True : ne lève pas d'erreur si le dossier existe déjà
        # Pourquoi exist_ok=True ? Permet d'appeler plusieurs fois sans erreur
        # Alternative : Vérifier avec os.path.exists() avant, mais exist_ok=True est plus simple
        os.makedirs(directory, exist_ok=True)
        # Affiche un message de confirmation
        # f-string : format moderne Python 3.6+
        print(f"[OK] Dossier cree/verifie: {directory}")

def get_model_paths():
    """
    Retourner tous les chemins des modèles
    
    Cette fonction retourne un dictionnaire mappant les noms de modèles
    à leurs chemins de fichiers. Utile pour itérer sur tous les modèles.
    
    Returns:
        dict : Dictionnaire {nom_modele: chemin_fichier}
            Exemple : {'logistic_regression': 'models/Logistic_Regression_optimized.pkl'}
    
    Pourquoi cette fonction ?
    - Centralise l'accès aux chemins des modèles
    - Facilite l'itération sur tous les modèles
    - Alternative : Accéder directement aux variables, mais moins organisé
    """
    # Retourne un dictionnaire avec tous les chemins des modèles
    # Structure : clé = nom standardisé, valeur = chemin complet
    return {
        # 'logistic_regression' : nom standardisé (minuscules, underscore)
        # LOGISTIC_REGRESSION_PATH : chemin complet défini plus haut
        'logistic_regression': LOGISTIC_REGRESSION_PATH,
        # Même principe pour les autres modèles
        'random_forest': RANDOM_FOREST_PATH,
        'svm': SVM_PATH,
        'tensorflow': TENSORFLOW_PATH,
        # 'scaler' : pas un modèle, mais nécessaire pour les prédictions
        'scaler': SCALER_PATH
    }

def get_data_paths():
    """
    Retourner tous les chemins des données
    
    Cette fonction retourne un dictionnaire mappant les noms de données
    à leurs chemins de fichiers. Utile pour accéder aux données de manière centralisée.
    
    Returns:
        dict : Dictionnaire {nom_donnee: chemin_fichier}
            Exemple : {'X_specific': 'dataset/X_specific.npy'}
    
    Pourquoi cette fonction ?
    - Centralise l'accès aux chemins des données
    - Facilite l'itération sur toutes les données
    - Alternative : Accéder directement aux variables, mais moins organisé
    """
    # Retourne un dictionnaire avec tous les chemins des données
    return {
        # 'tableau' : image du tableau de nombres
        'tableau': TABLEAU_PATH,
        # 'X_specific' : features sauvegardées
        'X_specific': X_SPECIFIC_PATH,
        # 'y_specific' : labels sauvegardés
        'y_specific': Y_SPECIFIC_PATH
    }

# Bloc exécuté seulement si le fichier est exécuté directement (pas importé)
# if __name__ == "__main__" : pattern standard Python pour scripts exécutables
# Utile pour tester ce module indépendamment
if __name__ == "__main__":
    # Affiche un en-tête
    print("==================================================")
    print("Configuration des chemins du projet")
    print("==================================================")
    
    # Crée tous les dossiers nécessaires
    ensure_directories()
    
    # Affiche les chemins des modèles
    print("\nChemins des modèles:")
    # Itère sur le dictionnaire retourné par get_model_paths()
    # .items() : retourne (clé, valeur) pour chaque entrée
    for name, path in get_model_paths().items():
        # Affiche chaque chemin avec indentation (2 espaces)
        # f-string : format moderne
        print(f"  {name}: {path}")
    
    # Affiche les chemins des données
    print("\nChemins des données:")
    # Même principe que pour les modèles
    for name, path in get_data_paths().items():
        print(f"  {name}: {path}")
