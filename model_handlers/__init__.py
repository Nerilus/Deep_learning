"""
Registre central des gestionnaires de modèles.
Chaque gestionnaire encapsule la création, l'entraînement,
l'évaluation et la persistance de son modèle.

Ce fichier sert de point d'entrée unique pour accéder à tous les handlers.
Il implémente le pattern "Registry" : un dictionnaire centralisé qui mappe
les noms de modèles à leurs handlers respectifs.

Pourquoi ce pattern ?
- Point d'accès unique : pas besoin d'importer chaque handler individuellement
- Facilite l'ajout de nouveaux modèles : juste ajouter au dictionnaire
- Permet de valider les noms de modèles de manière centralisée
- Alternative : Importer chaque handler directement, mais moins organisé
"""
# from __future__ import annotations : permet annotations de type sans guillemets
# Utile pour compatibilité Python < 3.10
from __future__ import annotations

# Dict : type hint pour le dictionnaire MODEL_HANDLERS
# Indique que c'est un dictionnaire (clé: valeur)
from typing import Dict

# Imports relatifs (le . signifie "depuis le même package")
# Pourquoi imports relatifs ? Plus portable, ne dépend pas de la structure du projet
# Alternative : from model_handlers.logistic_regression_handler import ..., mais plus verbeux
from . import (
    # Importe le module logistic_regression_handler
    # Ce module contient toutes les fonctions pour la régression logistique
    logistic_regression_handler,
    # Importe le module random_forest_handler
    # Ce module contient toutes les fonctions pour Random Forest
    random_forest_handler,
    # Importe le module svm_handler
    # Ce module contient toutes les fonctions pour SVM
    svm_handler,
    # Importe le module tensorflow_handler
    # Ce module contient toutes les fonctions pour TensorFlow
    tensorflow_handler,
)

# Dictionnaire global qui mappe les noms de modèles à leurs handlers
# Pourquoi dictionnaire ? Accès rapide O(1) par nom de modèle
# Structure : {"nom_modele": module_handler}
# Exemple : MODEL_HANDLERS["logistic_regression"] → logistic_regression_handler
MODEL_HANDLERS: Dict[str, object] = {
    # Clé : "logistic_regression" (nom standardisé en minuscules avec underscore)
    # Valeur : module logistic_regression_handler
    # Pourquoi ce nom ? Convention Python : minuscules, underscore pour séparer les mots
    "logistic_regression": logistic_regression_handler,
    # Clé : "random_forest" (nom standardisé)
    # Valeur : module random_forest_handler
    "random_forest": random_forest_handler,
    # Clé : "svm" (nom court, acronyme)
    # Valeur : module svm_handler
    "svm": svm_handler,
    # Clé : "tensorflow" (nom de la bibliothèque)
    # Valeur : module tensorflow_handler
    "tensorflow": tensorflow_handler,
}


def get_model_handler(model_name: str):
    """
    Retourne le gestionnaire associé au modèle demandé.
    
    Cette fonction implémente le pattern "Factory" : crée/retourne l'objet
    approprié selon le nom fourni.
    
    Args:
        model_name : Nom du modèle (ex: "logistic_regression", "tensorflow")
            Peut être en minuscules, majuscules, ou mixte (normalisé en minuscules)
    
    Returns:
        object : Module handler correspondant au modèle
        
    Raises:
        ValueError : Si le modèle n'est pas supporté
    
    Exemple d'utilisation :
        handler = get_model_handler("tensorflow")
        model = handler.create_model(...)
    
    Pourquoi cette fonction ?
    - Validation centralisée : vérifie que le modèle existe
    - Normalisation : convertit en minuscules pour flexibilité
    - Messages d'erreur clairs : liste les modèles disponibles
    - Alternative : Accéder directement à MODEL_HANDLERS, mais moins sûr
    """
    # Normalise le nom en minuscules
    # Pourquoi .lower() ? Permet flexibilité : "TensorFlow", "TENSORFLOW", "tensorflow" → tous valides
    # Alternative : Exiger exactement le bon casse, mais moins user-friendly
    key = model_name.lower()
    
    # Vérifie si le modèle existe dans le registre
    # Pourquoi "not in" ? Plus lisible que "key not in MODEL_HANDLERS"
    # Si le modèle n'existe pas, on lève une erreur explicite
    if key not in MODEL_HANDLERS:
        # Génère la liste des modèles disponibles pour le message d'erreur
        # ", ".join() : joint les clés avec des virgules et espaces
        # Exemple : "logistic_regression, random_forest, svm, tensorflow"
        available = ", ".join(MODEL_HANDLERS.keys())
        # Lève une ValueError avec message explicite
        # Pourquoi ValueError ? Erreur de valeur invalide (nom de modèle incorrect)
        # Alternative : KeyError serait plus approprié, mais ValueError est plus clair
        # Le message inclut le nom invalide et la liste des modèles disponibles
        raise ValueError(f"Modèle '{model_name}' non supporté. Disponibles: {available}")
    
    # Retourne le handler correspondant
    # MODEL_HANDLERS[key] : accès O(1) au handler via le dictionnaire
    return MODEL_HANDLERS[key]


# __all__ : liste des symboles exportés publiquement par ce module
# Utile pour "from model_handlers import *" (bien que généralement déconseillé)
# Aide aussi les outils de documentation et d'autocomplétion
__all__ = [
    # MODEL_HANDLERS : dictionnaire accessible publiquement
    # Permet d'itérer sur tous les modèles disponibles si besoin
    "MODEL_HANDLERS",
    # get_model_handler : fonction publique principale
    # C'est la fonction recommandée pour obtenir un handler
    "get_model_handler",
]
