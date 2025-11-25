"""
Gestionnaire pour le modèle SVM (Support Vector Machine).

Ce handler encapsule toutes les opérations liées à SVM :
- Création du modèle avec hyperparamètres configurables
- Entraînement sur les données
- Évaluation des performances
- Sauvegarde/chargement du modèle
- Ré-entraînement avec nouveaux hyperparamètres

SVM (Support Vector Machine) : algorithme de classification
- Trouve l'hyperplan optimal qui sépare les classes
- Bon pour données non-linéaires (avec kernel)
- Peut être lent sur gros datasets
- Nécessite probability=True pour obtenir predict_proba()
"""
# from __future__ import annotations : annotations de type sans guillemets
from __future__ import annotations

# os : pour créer les dossiers
import os
# json : pour métadonnées
import json
# pickle : pour sauvegarder modèles scikit-learn
import pickle
# datetime : pour timestamp
from datetime import datetime
# Type hints
from typing import Tuple, Optional, Dict, Any

# accuracy_score : métrique d'évaluation
from sklearn.metrics import accuracy_score
# SVC : Support Vector Classifier (SVM pour classification)
# Pourquoi SVC et pas SVM ? SVC est la classe scikit-learn pour classification
# Alternative : SVR pour régression, mais ici on fait de la classification
from sklearn.svm import SVC

# Dictionnaire des paramètres par défaut pour SVM
DEFAULT_PARAMS = {
    # random_state : graine pour reproductibilité
    "random_state": 42,
    # kernel : type de noyau (fonction de transformation)
    # "rbf" : Radial Basis Function (gaussien), bon pour données non-linéaires
    # Alternative : "linear" (plus rapide mais linéaire), "poly" (polynomial)
    # Choix : "rbf" car meilleur pour données complexes comme images
    "kernel": "rbf",
    # C : paramètre de régularisation (pénalité pour mauvaises classifications)
    # Plus C est élevé, plus le modèle essaie de bien classer tous les points
    # Pourquoi 1.0 ? Valeur par défaut standard, bon compromis
    # Alternative : 0.1 (plus régularisé), 10.0 (moins régularisé)
    "C": 1.0,
    # probability : activer l'estimation des probabilités
    # True = permet d'utiliser predict_proba() (nécessaire pour confiance)
    # Pourquoi True ? On veut les probabilités pour calculer la confiance
    # Note : Ralentit légèrement l'entraînement mais nécessaire
    "probability": True,  # nécessaire pour obtenir predict_proba
}


def create_model(**overrides) -> SVC:
    """
    Instancie un modèle SVM paramétré.
    
    **overrides : hyperparamètres personnalisés
    Exemple : create_model(C=10.0, kernel="rbf", gamma="scale")
    
    Returns:
        SVC : modèle non entraîné
    """
    # Copie les paramètres par défaut
    params = DEFAULT_PARAMS.copy()
    # Met à jour avec les overrides
    params.update(overrides)
    # Crée le modèle
    return SVC(**params)


def train_model(model: SVC, X_train, y_train) -> SVC:
    """
    Entraîne le SVM.
    
    SVM peut être lent sur gros datasets car complexité O(n²) ou O(n³).
    Pour MNIST complet, peut prendre plusieurs minutes.
    
    Args:
        model : Modèle non entraîné
        X_train : Features d'entraînement
        y_train : Labels d'entraînement
    
    Returns:
        SVC : Modèle entraîné
    """
    # .fit() : entraîne le SVM (trouve les vecteurs de support)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: SVC, X_test, y_test) -> Tuple[float, object]:
    """
    Retourne l'accuracy et les prédictions du SVM.
    
    Args:
        model : Modèle entraîné
        X_test : Features de test
        y_test : Labels de test
    
    Returns:
        Tuple[float, object] : (accuracy, prédictions)
    """
    # .predict() : fait les prédictions
    y_pred = model.predict(X_test)
    # Calcule l'accuracy
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy, y_pred


def save_model(model: SVC, filepath: str) -> None:
    """
    Sauvegarde du modèle SVM (pickle).
    
    Args:
        model : Modèle entraîné
        filepath : Chemin du fichier .pkl
    """
    # "wb" : mode écriture binaire
    with open(filepath, "wb") as f:
        # Sérialise le modèle (vecteurs de support + paramètres)
        pickle.dump(model, f)


def load_model(filepath: str) -> SVC:
    """
    Chargement d'un modèle SVM sérialisé.
    
    Args:
        filepath : Chemin du fichier .pkl
    
    Returns:
        SVC : Modèle chargé
    """
    # "rb" : mode lecture binaire
    with open(filepath, "rb") as f:
        # Désérialise le modèle
        return pickle.load(f)


def retrain_and_save(
    X_train,
    y_train,
    X_test,
    y_test,
    filepath: str,
    **hyperparams
) -> Tuple[SVC, float, str]:
    """
    Ré-entraîne et sauvegarde un modèle avec de nouveaux hyperparamètres.
    
    Args:
        X_train, y_train : Données d'entraînement
        X_test, y_test : Données de test
        filepath : Chemin de sauvegarde
        **hyperparams : Hyperparamètres personnalisés
            Exemple : C=100.0, gamma="scale", kernel="rbf"
    
    Returns:
        Tuple : (modèle entraîné, accuracy, chemin fichier)
    """
    # Créer le modèle
    model = create_model(**hyperparams)
    
    # Entraîner
    model = train_model(model, X_train, y_train)
    
    # Évaluer
    accuracy, y_pred = evaluate_model(model, X_test, y_test)
    
    # Créer le dossier
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Sauvegarder le modèle
    save_model(model, filepath)
    
    # Sauvegarder métadonnées
    metadata = {
        "model_name": "svm",
        "hyperparameters": hyperparams if hyperparams else DEFAULT_PARAMS,
        "accuracy": float(accuracy),
        "timestamp": datetime.now().isoformat(),
        "filepath": filepath
    }
    
    # Chemin des métadonnées
    metadata_path = filepath.replace(".pkl", "_metadata.json")
    # Écrire en JSON
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    # Messages
    print(f"[OK] Modèle ré-entraîné et sauvegardé: {filepath}")
    print(f"[OK] Accuracy: {accuracy:.4f}")
    print(f"[OK] Métadonnées: {metadata_path}")
    
    return model, accuracy, filepath


# Symboles exportés
__all__ = [
    "create_model",
    "train_model",
    "evaluate_model",
    "save_model",
    "load_model",
    "retrain_and_save",
]
