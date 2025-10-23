"""
Configuration générale du projet
Paramètres de configuration pour tous les composants
"""
import os

# Chemins de base
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Configuration des modèles
MODEL_CONFIG = {
    'logistic_regression': {
        'random_state': 42,
        'max_iter': 1000,
        'solver': 'lbfgs'
    },
    'random_forest': {
        'n_estimators': 100,
        'random_state': 42,
        'max_depth': 10
    },
    'svm': {
        'random_state': 42,
        'kernel': 'rbf',
        'C': 1.0
    },
    'tensorflow': {
        'epochs': 50,
        'batch_size': 128,
        'validation_split': 0.2
    }
}

# Configuration des données
DATA_CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'normalize': True,
    'flatten': True
}

# Configuration des visualisations
PLOT_CONFIG = {
    'figsize': (12, 8),
    'dpi': 300,
    'bbox_inches': 'tight',
    'colors': ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
}

# Configuration des chemins
PATHS_CONFIG = {
    'dataset_dir': os.path.join(BASE_DIR, 'dataset'),
    'models_dir': os.path.join(BASE_DIR, 'models'),
    'plots_dir': os.path.join(BASE_DIR, 'plots'),
    'examples_dir': os.path.join(BASE_DIR, 'examples')
}

# Configuration des performances
PERFORMANCE_CONFIG = {
    'target_accuracy': 0.8,
    'min_confidence': 0.5,
    'max_epochs': 100
}

# Configuration des logs
LOG_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'filename': 'project.log'
}
