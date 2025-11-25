"""
Gestionnaire pour le modèle de régression logistique.
Centralise la création, l'entraînement, l'évaluation et la persistance.

Ce handler encapsule toutes les opérations liées à la régression logistique :
- Création du modèle avec hyperparamètres configurables
- Entraînement sur les données
- Évaluation des performances
- Sauvegarde/chargement du modèle
- Ré-entraînement avec nouveaux hyperparamètres

Pourquoi un handler séparé ?
- Séparation des responsabilités : chaque modèle a sa propre logique
- Facilite l'ajout de nouveaux modèles
- Permet de changer l'implémentation d'un modèle sans affecter les autres
"""
# from __future__ import annotations : permet d'utiliser les annotations de type sans guillemets
# Exemple : def f(x: int) -> str au lieu de def f(x: 'int') -> 'str'
# Nécessaire pour Python < 3.10, mais bon à avoir pour compatibilité
from __future__ import annotations

# os : pour créer les dossiers si nécessaire lors de la sauvegarde
# Utilisé dans retrain_and_save() pour s'assurer que le dossier de destination existe
import os
# json : pour sauvegarder les métadonnées (hyperparamètres, accuracy, timestamp)
# Format JSON : lisible, standard, facile à parser
import json
# pickle : format de sérialisation Python standard pour sauvegarder les modèles scikit-learn
# Pourquoi pickle ? Format natif Python, préserve tous les attributs du modèle
# Alternative : joblib (plus rapide pour gros objets), mais pickle est standard
import pickle
# datetime : pour ajouter un timestamp aux métadonnées
# Permet de savoir quand le modèle a été entraîné
from datetime import datetime
# Type hints pour la clarté et la validation
# Tuple : pour retourner plusieurs valeurs (accuracy, prédictions)
# Optional : pour paramètres optionnels
# Dict, Any : pour dictionnaires avec clés/valeurs de types variés
from typing import Tuple, Optional, Dict, Any

# Import du modèle LogisticRegression de scikit-learn
# Pourquoi scikit-learn ? Bibliothèque standard pour ML, bien optimisée
from sklearn.linear_model import LogisticRegression
# accuracy_score : métrique pour évaluer les performances
# Pourquoi accuracy ? Métrique simple et intuitive pour classification
# Alternative : precision, recall, f1-score, mais accuracy est le standard pour débuter
from sklearn.metrics import accuracy_score

# Dictionnaire des paramètres par défaut pour la régression logistique
# Pourquoi un dictionnaire ? Facilite la modification et la réutilisation
# Alternative : Paramètres en dur dans create_model(), mais dict est plus flexible
DEFAULT_PARAMS = {
    # random_state : graine pour la reproductibilité
    # Pourquoi 42 ? Nombre classique en programmation (référence "Hitchhiker's Guide")
    # Alternative : N'importe quel nombre fixe, mais 42 est une convention
    "random_state": 42,
    # max_iter : nombre maximum d'itérations pour la convergence
    # Pourquoi 1000 ? Suffisant pour la plupart des cas, évite boucles infinies
    # Alternative : Plus élevé (2000, 5000) pour cas difficiles, mais plus lent
    "max_iter": 1000,
    # solver : algorithme d'optimisation
    # "lbfgs" : Limited-memory BFGS, bon pour petits datasets, rapide
    # Alternative : "liblinear" (plus rapide mais moins précis), "saga" (pour gros datasets)
    # Choix : "lbfgs" car bon compromis vitesse/précision pour MNIST
    "solver": "lbfgs",
    # multi_class : stratégie pour classification multi-classes
    # "auto" : choisit automatiquement la meilleure stratégie selon le solver
    # Alternative : "ovr" (One-vs-Rest), "multinomial" (plus précis mais plus lent)
    # Choix : "auto" pour laisser scikit-learn choisir
    "multi_class": "auto",
}


def create_model(**overrides) -> LogisticRegression:
    """
    Instancie un modèle de régression logistique configuré.
    
    **overrides : permet de passer des hyperparamètres personnalisés
    Exemple : create_model(C=10.0, max_iter=2000)
    
    Pourquoi **overrides ?
    - Permet de surcharger les paramètres par défaut
    - Flexible : on peut passer n'importe quel paramètre de LogisticRegression
    - Alternative : Paramètres nommés explicites, mais **overrides est plus flexible
    
    Returns:
        LogisticRegression : modèle non entraîné, prêt à être entraîné
    """
    # Copie le dictionnaire des paramètres par défaut
    # Pourquoi .copy() ? Évite de modifier DEFAULT_PARAMS (mutation)
    # Alternative : dict(DEFAULT_PARAMS), mais .copy() est plus explicite
    params = DEFAULT_PARAMS.copy()
    # Met à jour avec les paramètres personnalisés (overrides)
    # .update() : fusionne les deux dictionnaires, les overrides écrasent les défauts
    # Exemple : si overrides={'C': 10.0}, params['C'] = 10.0 (même si pas dans DEFAULT_PARAMS)
    params.update(overrides)
    # Crée et retourne le modèle avec les paramètres fusionnés
    # **params : décompresse le dict en arguments nommés
    # Équivalent à : LogisticRegression(random_state=42, max_iter=1000, ...)
    return LogisticRegression(**params)


def train_model(model: LogisticRegression, X_train, y_train) -> LogisticRegression:
    """
    Entraîne le modèle sur les données fournies.
    
    Args:
        model : Modèle non entraîné (créé par create_model())
        X_train : Features d'entraînement (array numpy de shape (n_samples, n_features))
        y_train : Labels d'entraînement (array numpy de shape (n_samples,))
    
    Returns:
        LogisticRegression : Le même modèle, mais maintenant entraîné (modifié in-place)
    
    Note : model.fit() modifie le modèle in-place, mais on retourne quand même
    pour cohérence avec l'interface des autres handlers
    """
    # .fit() : méthode standard scikit-learn pour entraîner un modèle
    # Modifie le modèle in-place (ajoute les coefficients appris)
    # Pourquoi in-place ? Économise la mémoire, pas besoin de créer un nouveau modèle
    model.fit(X_train, y_train)
    # Retourne le modèle entraîné (même référence, mais maintenant entraîné)
    return model


def evaluate_model(model: LogisticRegression, X_test, y_test) -> Tuple[float, object]:
    """
    Retourne l'accuracy et les prédictions sur l'échantillon de test.
    
    Args:
        model : Modèle entraîné
        X_test : Features de test (array numpy)
        y_test : Labels de test (vraies valeurs, pour comparaison)
    
    Returns:
        Tuple[float, object] :
            - float : accuracy (proportion de prédictions correctes, 0-1)
            - object : prédictions (array numpy des chiffres prédits)
    
    Pourquoi retourner un Tuple ?
    - Permet de récupérer à la fois la métrique et les prédictions
    - Alternative : Retourner seulement accuracy, mais les prédictions sont utiles pour analyse
    """
    # .predict() : fait les prédictions sur X_test
    # Retourne un array numpy avec les classes prédites (0-9)
    y_pred = model.predict(X_test)
    # accuracy_score : compare y_test (vraies valeurs) avec y_pred (prédictions)
    # Retourne un float entre 0 et 1 (0 = 0% correct, 1 = 100% correct)
    # Formule : (nombre de prédictions correctes) / (nombre total de prédictions)
    accuracy = accuracy_score(y_test, y_pred)
    # Retourne les deux valeurs dans un tuple
    return accuracy, y_pred


def save_model(model: LogisticRegression, filepath: str) -> None:
    """
    Sauvegarde le modèle entraîné dans un fichier .pkl.
    
    Args:
        model : Modèle entraîné à sauvegarder
        filepath : Chemin complet du fichier (ex: "models/logistic_regression.pkl")
    
    Returns:
        None (fonction avec effet de bord : écriture fichier)
    
    Pourquoi pickle ?
    - Format natif Python, préserve tous les attributs du modèle
    - Simple à utiliser (une ligne)
    - Alternative : joblib (plus rapide pour gros objets), mais pickle est standard
    
    Pourquoi .pkl extension ?
    - Convention pour fichiers pickle
    - Alternative : .pickle, mais .pkl est plus court et courant
    """
    # "wb" : mode écriture binaire (write binary)
    # Pourquoi binaire ? pickle nécessite le mode binaire
    # Alternative : "w" (texte) ne fonctionnerait pas avec pickle
    with open(filepath, "wb") as f:
        # pickle.dump() : sérialise le modèle et l'écrit dans le fichier
        # Préserve tous les attributs : coefficients, intercept, paramètres, etc.
        pickle.dump(model, f)
    # Le fichier est automatiquement fermé à la sortie du bloc with


def load_model(filepath: str) -> LogisticRegression:
    """
    Charge un modèle de régression logistique depuis un fichier .pkl.
    
    Args:
        filepath : Chemin du fichier .pkl contenant le modèle sauvegardé
    
    Returns:
        LogisticRegression : Modèle chargé, prêt à faire des prédictions
    
    Note : Le modèle doit avoir été sauvegardé avec save_model() ou pickle.dump()
    """
    # "rb" : mode lecture binaire (read binary)
    # Pourquoi binaire ? pickle nécessite le mode binaire
    with open(filepath, "rb") as f:
        # pickle.load() : désérialise le modèle depuis le fichier
        # Restaure tous les attributs : coefficients, intercept, paramètres, etc.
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
    
    Cette fonction combine toutes les étapes en une seule :
    1. Création du modèle avec nouveaux hyperparamètres
    2. Entraînement
    3. Évaluation
    4. Sauvegarde du modèle
    5. Sauvegarde des métadonnées (JSON)
    
    Args:
        X_train, y_train : Données d'entraînement
        X_test, y_test : Données de test pour l'évaluation
        filepath : Chemin où sauvegarder le modèle (ex: "models/my_model.pkl")
        **hyperparams : Hyperparamètres à utiliser (remplacent les valeurs par défaut)
            Exemple : C=10.0, max_iter=2000
    
    Returns:
        Tuple contenant :
            - LogisticRegression : Modèle entraîné
            - float : Accuracy sur les données de test
            - str : Chemin du fichier sauvegardé
    
    Pourquoi cette fonction ?
    - Simplifie le workflow : une seule fonction au lieu de 4 appels séparés
    - Utile pour le ré-entraînement avec nouveaux hyperparamètres
    - Alternative : Appeler create/train/evaluate/save séparément, mais moins pratique
    """
    # Créer le modèle avec les nouveaux hyperparamètres
    # **hyperparams : décompresse les hyperparamètres personnalisés
    model = create_model(**hyperparams)
    
    # Entraîner le modèle sur les données d'entraînement
    model = train_model(model, X_train, y_train)
    
    # Évaluer le modèle sur les données de test
    # Récupère accuracy (pour retour) et y_pred (non utilisé ici, mais récupéré)
    accuracy, y_pred = evaluate_model(model, X_test, y_test)
    
    # Créer le dossier si nécessaire
    # os.path.dirname() : extrait le dossier parent (ex: "models" depuis "models/file.pkl")
    # os.makedirs(..., exist_ok=True) : crée le dossier s'il n'existe pas
    # exist_ok=True : ne lève pas d'erreur si le dossier existe déjà
    # Alternative : Vérifier avec os.path.exists(), mais exist_ok=True est plus simple
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Sauvegarder le modèle dans le fichier
    save_model(model, filepath)
    
    # Sauvegarder les métadonnées (hyperparamètres et performance)
    # Pourquoi des métadonnées séparées ?
    # - Permet de connaître les hyperparamètres utilisés sans charger le modèle
    # - Permet de comparer les performances de différents modèles
    # - Format JSON : lisible par humains et machines
    metadata = {
        # Nom du modèle (pour identification)
        "model_name": "logistic_regression",
        # Hyperparamètres utilisés (soit ceux passés, soit les défauts)
        # hyperparams if hyperparams : si hyperparams n'est pas vide, l'utiliser
        # else DEFAULT_PARAMS : sinon utiliser les paramètres par défaut
        "hyperparameters": hyperparams if hyperparams else DEFAULT_PARAMS,
        # Accuracy convertie en float (pour sérialisation JSON)
        # Pourquoi float() ? accuracy est déjà float, mais explicite pour JSON
        "accuracy": float(accuracy),
        # Timestamp ISO 8601 (format standard : "2024-01-15T10:30:45.123456")
        # datetime.now() : heure actuelle
        # .isoformat() : convertit en string ISO 8601
        "timestamp": datetime.now().isoformat(),
        # Chemin du fichier modèle (pour référence)
        "filepath": filepath
    }
    
    # Génère le chemin du fichier de métadonnées
    # .replace(".pkl", "_metadata.json") : remplace l'extension
    # Exemple : "models/model.pkl" → "models/model_metadata.json"
    metadata_path = filepath.replace(".pkl", "_metadata.json")
    # Écrit les métadonnées en JSON
    # "w" : mode écriture texte (JSON est texte)
    # encoding='utf-8' : encodage UTF-8 (standard, supporte tous les caractères)
    with open(metadata_path, 'w', encoding='utf-8') as f:
        # json.dump() : sérialise le dictionnaire en JSON et l'écrit dans le fichier
        # indent=2 : indentation de 2 espaces (pour lisibilité)
        # ensure_ascii=False : permet les caractères non-ASCII (accents, etc.)
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    # Affiche des messages de confirmation
    # f-string : format moderne Python 3.6+ (plus lisible que .format() ou %)
    print(f"[OK] Modèle ré-entraîné et sauvegardé: {filepath}")
    # .4f : format float avec 4 décimales (ex: 0.9870)
    print(f"[OK] Accuracy: {accuracy:.4f}")
    print(f"[OK] Métadonnées: {metadata_path}")
    
    # Retourne le modèle, l'accuracy et le chemin (pour utilisation ultérieure)
    return model, accuracy, filepath


# __all__ : liste des symboles exportés par ce module
# Utile pour "from module import *" (bien que généralement déconseillé)
# Aide aussi les outils de documentation à savoir ce qui est public
__all__ = [
    "create_model",      # Fonction publique : créer un modèle
    "train_model",       # Fonction publique : entraîner un modèle
    "evaluate_model",    # Fonction publique : évaluer un modèle
    "save_model",        # Fonction publique : sauvegarder un modèle
    "load_model",       # Fonction publique : charger un modèle
    "retrain_and_save", # Fonction publique : ré-entraîner et sauvegarder
]
