"""
Gestionnaire pour le modèle de régression logistique.
Centralise la création, l'entraînement, l'évaluation et la persistance.
"""
from __future__ import annotations

import os
import json
import pickle
from datetime import datetime
from typing import Tuple, Optional, Dict, Any

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

DEFAULT_PARAMS = {
    "random_state": 42,
    "max_iter": 1000,
    "solver": "lbfgs",
    "multi_class": "auto",
}


def create_model(**overrides) -> LogisticRegression:
    """Instancie un modèle de régression logistique configuré."""
    params = DEFAULT_PARAMS.copy()
    params.update(overrides)
    return LogisticRegression(**params)


def train_model(model: LogisticRegression, X_train, y_train) -> LogisticRegression:
    """Entraîne le modèle sur les données fournies."""
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: LogisticRegression, X_test, y_test) -> Tuple[float, object]:
    """Retourne l'accuracy et les prédictions sur l'échantillon de test."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy, y_pred


def save_model(model: LogisticRegression, filepath: str) -> None:
    """Sauvegarde le modèle entraîné dans un fichier .pkl."""
    with open(filepath, "wb") as f:
        pickle.dump(model, f)


def load_model(filepath: str) -> LogisticRegression:
    """Charge un modèle de régression logistique depuis un fichier .pkl."""
    with open(filepath, "rb") as f:
        return pickle.load(f)


def retrain_and_save(
    X_train,
    y_train,
    X_test,
    y_test,
    filepath: str,
    **hyperparams
) -> Tuple[LogisticRegression, float, str]:
    """
    Ré-entraîne et sauvegarde un modèle avec de nouveaux hyperparamètres.
    
    Args:
        X_train, y_train: Données d'entraînement
        X_test, y_test: Données de test pour l'évaluation
        filepath: Chemin où sauvegarder le modèle
        **hyperparams: Hyperparamètres à utiliser (remplacent les valeurs par défaut)
        
    Returns:
        Tuple (modèle entraîné, accuracy, chemin du fichier sauvegardé)
    """
    # Créer le modèle avec les nouveaux hyperparamètres
    model = create_model(**hyperparams)
    
    # Entraîner le modèle
    model = train_model(model, X_train, y_train)
    
    # Évaluer le modèle
    accuracy, y_pred = evaluate_model(model, X_test, y_test)
    
    # Créer le dossier si nécessaire
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Sauvegarder le modèle
    save_model(model, filepath)
    
    # Sauvegarder les métadonnées (hyperparamètres et performance)
    metadata = {
        "model_name": "logistic_regression",
        "hyperparameters": hyperparams if hyperparams else DEFAULT_PARAMS,
        "accuracy": float(accuracy),
        "timestamp": datetime.now().isoformat(),
        "filepath": filepath
    }
    
    metadata_path = filepath.replace(".pkl", "_metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print(f"[OK] Modèle ré-entraîné et sauvegardé: {filepath}")
    print(f"[OK] Accuracy: {accuracy:.4f}")
    print(f"[OK] Métadonnées: {metadata_path}")
    
    return model, accuracy, filepath


__all__ = [
    "create_model",
    "train_model",
    "evaluate_model",
    "save_model",
    "load_model",
    "retrain_and_save",
]


