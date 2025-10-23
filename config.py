"""
Configuration centralisée pour le projet de reconnaissance de chiffres manuscrits MNIST

Ce fichier contient tous les paramètres configurables du projet pour faciliter
la personnalisation et l'expérimentation.
"""

# ==================== PARAMÈTRES GÉNÉRAUX ====================

# Nom du projet
PROJECT_NAME = "Projet de Reconnaissance de Chiffres Manuscrits MNIST"
PROJECT_VERSION = "1.0.0"
PROJECT_AUTHOR = "Assistant IA"

# ==================== PARAMÈTRES DE DONNÉES ====================

# Utiliser un échantillon réduit pour des tests rapides
USE_SAMPLE = True

# Taille de l'échantillon si USE_SAMPLE = True
SAMPLE_SIZE_TRAIN = 5000
SAMPLE_SIZE_TEST = 1000

# Paramètres de préprocessing
NORMALIZE_DATA = True
FLATTEN_IMAGES = True
USE_PCA = False
PCA_COMPONENTS = 50  # Nombre de composantes principales pour PCA

# ==================== PARAMÈTRES DES MODÈLES SCIKIT-LEARN ====================

# Paramètres pour Logistic Regression
LOGISTIC_REGRESSION_PARAMS = {
    'max_iter': 1000,
    'random_state': 42,
    'multi_class': 'ovr'
}

# Paramètres pour Random Forest
RANDOM_FOREST_PARAMS = {
    'n_estimators': 100,
    'random_state': 42,
    'n_jobs': -1
}

# Paramètres pour SVM
SVM_PARAMS = {
    'kernel': 'rbf',
    'random_state': 42,
    'probability': True
}

# ==================== PARAMÈTRES DU MODÈLE TENSORFLOW ====================

# Architecture du réseau de neurones
TF_LAYERS = [
    {'units': 128, 'activation': 'relu', 'dropout': 0.3},
    {'units': 64, 'activation': 'relu', 'dropout': 0.3},
    {'units': 32, 'activation': 'relu', 'dropout': None}
]

# Paramètres d'entraînement TensorFlow
TF_TRAINING_PARAMS = {
    'epochs': 20,
    'batch_size': 32,
    'validation_split': 0.1,
    'optimizer': 'adam',
    'loss': 'sparse_categorical_crossentropy',
    'metrics': ['accuracy']
}

# Callbacks TensorFlow
TF_CALLBACKS = {
    'early_stopping': True,
    'patience': 3,
    'restore_best_weights': True
}

# ==================== PARAMÈTRES DE VISUALISATION ====================

# Paramètres des graphiques
PLOT_PARAMS = {
    'figsize': (12, 8),
    'dpi': 300,
    'bbox_inches': 'tight',
    'save_format': 'png'
}

# Nombre d'échantillons à afficher dans les visualisations
N_SAMPLES_DISPLAY = 16

# Couleurs pour les visualisations
COLORS = {
    'correct': 'green',
    'incorrect': 'red',
    'primary': '#1f77b4',
    'secondary': '#ff7f0e'
}

# ==================== PARAMÈTRES DE SAUVEGARDE ====================

# Répertoires de sauvegarde
SAVE_DIRECTORIES = {
    'models': 'models',
    'data': 'saved_data',
    'plots': 'plots'
}

# Formats de sauvegarde
SAVE_FORMATS = {
    'sklearn': 'pkl',
    'tensorflow_keras': 'keras',
    'tensorflow_h5': 'h5',
    'data': 'npy',
    'plots': 'png'
}

# Préfixes des fichiers sauvegardés
FILE_PREFIXES = {
    'sklearn_model': '',
    'tensorflow_model': 'tensorflow_model',
    'test_data_x': 'X_test',
    'test_data_y': 'y_test',
    'scaler': 'scaler',
    'pca': 'pca',
    'results_summary': 'results_summary',
    'training_history': 'training_history',
    'models_comparison': 'models_comparison',
    'confusion_matrix': 'confusion_matrix',
    'predictions': 'predictions',
    'data_samples': 'data_samples'
}

# ==================== PARAMÈTRES DE LOGGING ====================

# Niveau de verbosité
VERBOSE = True

# Afficher les warnings
SHOW_WARNINGS = False

# Afficher les informations de progression
SHOW_PROGRESS = True

# ==================== PARAMÈTRES DE PERFORMANCE ====================

# Utiliser tous les cœurs disponibles
USE_ALL_CORES = True

# Paramètres de mémoire
MEMORY_EFFICIENT = False

# ==================== PARAMÈTRES DE VALIDATION ====================

# Taille de l'ensemble de validation pour TensorFlow
VALIDATION_SPLIT = 0.1

# Nombre de classes (fixe pour MNIST)
NUM_CLASSES = 10

# Dimensions des images MNIST
IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28
IMAGE_CHANNELS = 1

# ==================== PARAMÈTRES DE MÉTRIQUES ====================

# Métriques à calculer
METRICS_TO_CALCULATE = [
    'accuracy',
    'precision',
    'recall',
    'f1_score',
    'confusion_matrix'
]

# ==================== FONCTIONS UTILITAIRES ====================

def get_model_name(model_class):
    """
    Retourne le nom formaté d'un modèle pour la sauvegarde
    
    Args:
        model_class: Classe du modèle
        
    Returns:
        str: Nom formaté du modèle
    """
    name_mapping = {
        'LogisticRegression': 'Logistic_Regression',
        'RandomForestClassifier': 'Random_Forest',
        'SVC': 'SVM',
        'Sequential': 'TensorFlow'
    }
    
    class_name = model_class.__name__
    return name_mapping.get(class_name, class_name)

def get_save_path(directory, prefix, extension, timestamp):
    """
    Génère un chemin de sauvegarde complet
    
    Args:
        directory: Répertoire de sauvegarde
        prefix: Préfixe du fichier
        extension: Extension du fichier
        timestamp: Timestamp unique
        
    Returns:
        str: Chemin complet du fichier
    """
    import os
    filename = f"{prefix}_{timestamp}.{extension}"
    return os.path.join(directory, filename)

def validate_config():
    """
    Valide la configuration et retourne les erreurs éventuelles
    
    Returns:
        list: Liste des erreurs de configuration
    """
    errors = []
    
    # Validation des paramètres de données
    if USE_SAMPLE:
        if SAMPLE_SIZE_TRAIN <= 0:
            errors.append("SAMPLE_SIZE_TRAIN doit être positif")
        if SAMPLE_SIZE_TEST <= 0:
            errors.append("SAMPLE_SIZE_TEST doit être positif")
    
    # Validation des paramètres TensorFlow
    if TF_TRAINING_PARAMS['epochs'] <= 0:
        errors.append("Le nombre d'époques doit être positif")
    if TF_TRAINING_PARAMS['batch_size'] <= 0:
        errors.append("La taille des batches doit être positive")
    
    # Validation des répertoires
    for dir_name, dir_path in SAVE_DIRECTORIES.items():
        if not isinstance(dir_path, str) or len(dir_path) == 0:
            errors.append(f"Le répertoire {dir_name} doit être une chaîne non vide")
    
    return errors

# ==================== CONFIGURATIONS PRÉDÉFINIES ====================

# Configuration pour tests rapides
QUICK_TEST_CONFIG = {
    'USE_SAMPLE': True,
    'SAMPLE_SIZE_TRAIN': 1000,
    'SAMPLE_SIZE_TEST': 200,
    'TF_TRAINING_PARAMS': {'epochs': 5, 'batch_size': 32},
    'VERBOSE': False
}

# Configuration pour entraînement complet
FULL_TRAINING_CONFIG = {
    'USE_SAMPLE': False,
    'TF_TRAINING_PARAMS': {'epochs': 50, 'batch_size': 64},
    'VERBOSE': True
}

# Configuration pour expérimentation
EXPERIMENTAL_CONFIG = {
    'USE_PCA': True,
    'PCA_COMPONENTS': 100,
    'TF_LAYERS': [
        {'units': 256, 'activation': 'relu', 'dropout': 0.4},
        {'units': 128, 'activation': 'relu', 'dropout': 0.3},
        {'units': 64, 'activation': 'relu', 'dropout': 0.2}
    ]
}

def apply_config(config_dict):
    """
    Applique une configuration prédéfinie
    
    Args:
        config_dict: Dictionnaire de configuration à appliquer
    """
    globals().update(config_dict)
    print(f"Configuration appliquée: {list(config_dict.keys())}")

# ==================== EXEMPLE D'UTILISATION ====================

if __name__ == "__main__":
    # Valider la configuration
    errors = validate_config()
    if errors:
        print("Erreurs de configuration:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("Configuration valide ✓")
    
    # Exemple d'application d'une configuration prédéfinie
    print("\nExemple: Application de la configuration de test rapide")
    apply_config(QUICK_TEST_CONFIG)
    
    print(f"Échantillon utilisé: {USE_SAMPLE}")
    print(f"Taille échantillon d'entraînement: {SAMPLE_SIZE_TRAIN}")
    print(f"Époques TensorFlow: {TF_TRAINING_PARAMS['epochs']}")
