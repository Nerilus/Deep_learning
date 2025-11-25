"""
Registre central des gestionnaires de modèles.
Chaque gestionnaire encapsule la création, l'entraînement,
l'évaluation et la persistance de son modèle.
"""
from __future__ import annotations

from typing import Dict

from . import (
    logistic_regression_handler,
    random_forest_handler,
    svm_handler,
    tensorflow_handler,
)

MODEL_HANDLERS: Dict[str, object] = {
    "logistic_regression": logistic_regression_handler,
    "random_forest": random_forest_handler,
    "svm": svm_handler,
    "tensorflow": tensorflow_handler,
}


def get_model_handler(model_name: str):
    """Retourne le gestionnaire associé au modèle demandé."""
    key = model_name.lower()
    if key not in MODEL_HANDLERS:
        available = ", ".join(MODEL_HANDLERS.keys())
        raise ValueError(f"Modèle '{model_name}' non supporté. Disponibles: {available}")
    return MODEL_HANDLERS[key]


__all__ = [
    "MODEL_HANDLERS",
    "get_model_handler",
]


