"""
Configuration centralisée des chemins du projet
Gère tous les chemins et dossiers du projet
"""
import os

# Dossiers principaux
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

# Chemins spécifiques pour les données
TABLEAU_PATH = os.path.join(DATASET_DIR, "tableau-de-nombres.png")
X_SPECIFIC_PATH = os.path.join(DATASET_DIR, "X_specific.npy")
Y_SPECIFIC_PATH = os.path.join(DATASET_DIR, "y_specific.npy")

# Chemins spécifiques pour les modèles
LOGISTIC_REGRESSION_PATH = os.path.join(MODELS_DIR, "Logistic_Regression_optimized.pkl")
RANDOM_FOREST_PATH = os.path.join(MODELS_DIR, "Random_Forest_optimized.pkl")
SVM_PATH = os.path.join(MODELS_DIR, "SVM_optimized.pkl")
TENSORFLOW_PATH = os.path.join(MODELS_DIR, "tensorflow_optimized.keras")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler_optimized.pkl")

# Chemins spécifiques pour les visualisations
FONT_ANALYSIS_PATH = os.path.join(PLOTS_DIR, "tableau_font_analysis.png")
EXTRACTION_COMPARISON_PATH = os.path.join(PLOTS_DIR, "extraction_comparison.png")
OPTIMIZED_COMPARISON_PATH = os.path.join(PLOTS_DIR, "optimized_comparison.png")
TENSORFLOW_HISTORY_PATH = os.path.join(PLOTS_DIR, "tensorflow_optimized_history.png")

def ensure_directories():
    """Créer tous les dossiers nécessaires"""
    directories = [DATASET_DIR, MODELS_DIR, PLOTS_DIR]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"[OK] Dossier cree/verifie: {directory}")

def get_model_paths():
    """Retourner tous les chemins des modèles"""
    return {
        'logistic_regression': LOGISTIC_REGRESSION_PATH,
        'random_forest': RANDOM_FOREST_PATH,
        'svm': SVM_PATH,
        'tensorflow': TENSORFLOW_PATH,
        'scaler': SCALER_PATH
    }

def get_data_paths():
    """Retourner tous les chemins des données"""
    return {
        'tableau': TABLEAU_PATH,
        'X_specific': X_SPECIFIC_PATH,
        'y_specific': Y_SPECIFIC_PATH
    }

if __name__ == "__main__":
    print("==================================================")
    print("Configuration des chemins du projet")
    print("==================================================")
    ensure_directories()
    print("\nChemins des modèles:")
    for name, path in get_model_paths().items():
        print(f"  {name}: {path}")
    print("\nChemins des données:")
    for name, path in get_data_paths().items():
        print(f"  {name}: {path}")
