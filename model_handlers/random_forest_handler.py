"""
Gestionnaire pour le modèle Random Forest.

Ce handler encapsule toutes les opérations liées à Random Forest :
- Création du modèle avec hyperparamètres configurables
- Entraînement sur les données
- Évaluation des performances
- Sauvegarde/chargement du modèle
- Ré-entraînement avec nouveaux hyperparamètres

Random Forest : algorithme d'ensemble learning
- Crée plusieurs arbres de décision et combine leurs prédictions
- Résistant au surapprentissage (overfitting)
- Bonne performance générale (95.3% accuracy dans ce projet)
- Plus lent à entraîner que Logistic Regression mais plus précis
"""
# from __future__ import annotations : permet annotations de type sans guillemets
from __future__ import annotations

# os : pour créer les dossiers lors de la sauvegarde
import os
# json : pour sauvegarder les métadonnées
import json
# pickle : pour sauvegarder les modèles scikit-learn
import pickle
# datetime : pour timestamp dans les métadonnées
from datetime import datetime
# Type hints pour clarté
from typing import Tuple, Optional, Dict, Any

# Import du modèle RandomForestClassifier de scikit-learn
# Random Forest : ensemble de plusieurs arbres de décision
# Pourquoi scikit-learn ? Bibliothèque standard, bien optimisée, parallélisation
from sklearn.ensemble import RandomForestClassifier
# accuracy_score : métrique d'évaluation
from sklearn.metrics import accuracy_score

# Dictionnaire des paramètres par défaut pour Random Forest
DEFAULT_PARAMS = {
    # n_estimators : nombre d'arbres dans la forêt
    # Pourquoi 100 ? Bon compromis performance/temps
    # Plus d'arbres = meilleure performance mais plus lent
    # Alternative : 200-500 pour meilleure performance, 50 pour rapidité
    "n_estimators": 100,
    # random_state : graine pour reproductibilité
    # Pourquoi 42 ? Convention en programmation
    "random_state": 42,
    # max_depth : profondeur maximale des arbres
    # None = pas de limite (arbres peuvent grandir jusqu'à être purs)
    # Alternative : 10-20 pour éviter surapprentissage, None pour meilleure performance
    "max_depth": None,
    # n_jobs : nombre de jobs parallèles pour l'entraînement
    # -1 = utiliser tous les cœurs CPU disponibles
    # Pourquoi -1 ? Random Forest est facilement parallélisable, utilise tous les CPU
    # Alternative : 1 (séquentiel), 4 (4 cœurs), mais -1 est optimal
    "n_jobs": -1,
}


def create_model(**overrides) -> RandomForestClassifier:
    """
    Instancie une forêt aléatoire paramétrée.
    
    **overrides : hyperparamètres personnalisés
    Exemple : create_model(n_estimators=200, max_depth=20)
    
    Returns:
        RandomForestClassifier : modèle non entraîné
    """
    # Copie les paramètres par défaut (évite mutation)
    params = DEFAULT_PARAMS.copy()
    # Met à jour avec les overrides
    params.update(overrides)
    # Crée le modèle avec les paramètres fusionnés
    return RandomForestClassifier(**params)


def train_model(model: RandomForestClassifier, X_train, y_train) -> RandomForestClassifier:
    """
    Entraîne la forêt aléatoire.
    
    Random Forest entraîne plusieurs arbres en parallèle (si n_jobs=-1).
    Chaque arbre voit un sous-échantillon aléatoire des données (bootstrap).
    
    Args:
        model : Modèle non entraîné
        X_train : Features d'entraînement
        y_train : Labels d'entraînement
    
    Returns:
        RandomForestClassifier : Modèle entraîné (modifié in-place)
    """
    # .fit() : entraîne tous les arbres de la forêt
    # Modifie le modèle in-place
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: RandomForestClassifier, X_test, y_test) -> Tuple[float, object]:
    """
    Calcule l'accuracy et retourne les prédictions.
    
    Random Forest fait la prédiction en votant : chaque arbre vote,
    la classe avec le plus de votes gagne.
    
    Args:
        model : Modèle entraîné
        X_test : Features de test
        y_test : Labels de test (vraies valeurs)
    
    Returns:
        Tuple[float, object] : (accuracy, prédictions)
    """
    # .predict() : fait les prédictions (vote majoritaire des arbres)
    y_pred = model.predict(X_test)
    # Calcule l'accuracy
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy, y_pred


def save_model(model: RandomForestClassifier, filepath: str) -> None:
    """
    Sauvegarde du modèle scikit-learn.
    
    Random Forest peut être volumineux (plusieurs arbres),
    mais pickle gère bien les gros objets.
    
    Args:
        model : Modèle entraîné à sauvegarder
        filepath : Chemin du fichier .pkl
    """
    # "wb" : mode écriture binaire (nécessaire pour pickle)
    with open(filepath, "wb") as f:
        # Sérialise le modèle (tous les arbres + paramètres)
        pickle.dump(model, f)


def load_model(filepath: str) -> RandomForestClassifier:
    """
    Chargement d'un modèle Random Forest sérialisé.
    
    Args:
        filepath : Chemin du fichier .pkl
    
    Returns:
        RandomForestClassifier : Modèle chargé, prêt pour prédictions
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
) -> Tuple[RandomForestClassifier, float, str]:
    """
    Ré-entraîne et sauvegarde un modèle avec de nouveaux hyperparamètres.
    
    Cette fonction combine toutes les étapes en une seule.
    
    Args:
        X_train, y_train : Données d'entraînement
        X_test, y_test : Données de test
        filepath : Chemin de sauvegarde
        **hyperparams : Hyperparamètres personnalisés
            Exemple : n_estimators=300, max_depth=25
    
    Returns:
        Tuple : (modèle entraîné, accuracy, chemin fichier)
    """
    # Créer le modèle avec nouveaux hyperparamètres
    model = create_model(**hyperparams)
    
    # Entraîner le modèle
    model = train_model(model, X_train, y_train)
    
    # Évaluer le modèle
    accuracy, y_pred = evaluate_model(model, X_test, y_test)
    
    # Créer le dossier si nécessaire
    # os.path.dirname() : extrait le dossier parent
    # exist_ok=True : ne lève pas d'erreur si existe déjà
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Sauvegarder le modèle
    save_model(model, filepath)
    
    # Sauvegarder les métadonnées
    metadata = {
        "model_name": "random_forest",
        # hyperparams si fournis, sinon DEFAULT_PARAMS
        "hyperparameters": hyperparams if hyperparams else DEFAULT_PARAMS,
        # Convertit accuracy en float pour JSON
        "accuracy": float(accuracy),
        # Timestamp ISO 8601
        "timestamp": datetime.now().isoformat(),
        "filepath": filepath
    }
    
    # Génère le chemin des métadonnées
    # Remplace .pkl par _metadata.json
    metadata_path = filepath.replace(".pkl", "_metadata.json")
    # Écrit les métadonnées en JSON
    # "w" : mode écriture texte
    # encoding='utf-8' : encodage standard
    with open(metadata_path, 'w', encoding='utf-8') as f:
        # indent=2 : indentation pour lisibilité
        # ensure_ascii=False : permet caractères non-ASCII
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    # Messages de confirmation
    print(f"[OK] Modèle ré-entraîné et sauvegardé: {filepath}")
    # .4f : 4 décimales
    print(f"[OK] Accuracy: {accuracy:.4f}")
    print(f"[OK] Métadonnées: {metadata_path}")
    
    return model, accuracy, filepath


# Liste des symboles exportés publiquement
__all__ = [
    "create_model",
    "train_model",
    "evaluate_model",
    "save_model",
    "load_model",
    "retrain_and_save",
]
