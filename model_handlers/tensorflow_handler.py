"""
Gestionnaire pour le modèle TensorFlow (réseau dense).
"""
from __future__ import annotations

import os
import json
from datetime import datetime
from typing import Optional, Tuple, Dict, Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

DEFAULT_ARCHITECTURE = {
    "hidden_layers": [512, 256],
    "dropout_rate": 0.3,
    "activation": "relu",
    "output_activation": "softmax",
    "optimizer": "adam",
    "loss": "sparse_categorical_crossentropy",
    "metrics": ["accuracy"],
}


def create_model(input_shape: int = 784, num_classes: int = 10, **overrides) -> tf.keras.Model:
    """Crée et compile un réseau dense TensorFlow."""
    config = DEFAULT_ARCHITECTURE.copy()
    config.update(overrides)

    model = tf.keras.Sequential()
    model.add(tf.keras.layers.InputLayer(input_shape=(input_shape,)))

    for units in config["hidden_layers"]:
        model.add(tf.keras.layers.Dense(units, activation=config["activation"]))
        model.add(tf.keras.layers.Dropout(config["dropout_rate"]))

    model.add(tf.keras.layers.Dense(num_classes, activation=config["output_activation"]))

    model.compile(
        optimizer=config["optimizer"],
        loss=config["loss"],
        metrics=config["metrics"],
    )
    return model


def train_model(
    model: tf.keras.Model,
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    epochs: int = 50,
    batch_size: int = 128,
) -> Tuple[tf.keras.Model, tf.keras.callbacks.History]:
    """Entraîne le réseau TensorFlow et retourne le modèle et l'historique."""
    validation_data = (X_val, y_val) if X_val is not None else None
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        verbose=0,
    )
    return model, history


def evaluate_model(model: tf.keras.Model, X_test, y_test) -> Tuple[float, np.ndarray]:
    """Évalue le réseau sur les données de test."""
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy, y_pred


def save_model(model: tf.keras.Model, filepath: str) -> None:
    """Sauvegarde du modèle TensorFlow (.keras/.h5)."""
    model.save(filepath)


def load_model(filepath: str) -> tf.keras.Model:
    """Chargement d'un modèle TensorFlow."""
    return tf.keras.models.load_model(filepath)


def retrain_and_save(
    X_train,
    y_train,
    X_test,
    y_test,
    filepath: str,
    input_shape: int = 784,
    num_classes: int = 10,
    epochs: int = 50,
    batch_size: int = 128,
    validation_split: float = 0.2,
    **hyperparams
) -> Tuple[tf.keras.Model, float, str]:
    """
    Ré-entraîne et sauvegarde un modèle avec de nouveaux hyperparamètres.
    
    Args:
        X_train, y_train: Données d'entraînement
        X_test, y_test: Données de test pour l'évaluation
        filepath: Chemin où sauvegarder le modèle
        input_shape: Taille de l'entrée (par défaut 784 pour MNIST)
        num_classes: Nombre de classes (par défaut 10)
        epochs: Nombre d'époques d'entraînement
        batch_size: Taille du batch
        validation_split: Proportion des données d'entraînement à utiliser pour la validation
        **hyperparams: Hyperparamètres à utiliser (remplacent les valeurs par défaut)
        
    Returns:
        Tuple (modèle entraîné, accuracy, chemin du fichier sauvegardé)
    """
    # Séparer les données de validation
    n_val = int(len(X_train) * validation_split)
    X_val = X_train[:n_val]
    y_val = y_train[:n_val]
    X_train_fit = X_train[n_val:]
    y_train_fit = y_train[n_val:]
    
    # Créer le modèle avec les nouveaux hyperparamètres
    model = create_model(
        input_shape=input_shape,
        num_classes=num_classes,
        **{k: v for k, v in hyperparams.items() if k not in ["epochs", "batch_size", "validation_split"]}
    )
    
    # Entraîner le modèle
    model, history = train_model(
        model,
        X_train_fit,
        y_train_fit,
        X_val=X_val,
        y_val=y_val,
        epochs=epochs,
        batch_size=batch_size
    )
    
    # Évaluer le modèle
    accuracy, y_pred = evaluate_model(model, X_test, y_test)
    
    # Créer le dossier si nécessaire
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Sauvegarder le modèle
    save_model(model, filepath)
    
    # Sauvegarder les métadonnées (hyperparamètres et performance)
    all_hyperparams = {
        "input_shape": input_shape,
        "num_classes": num_classes,
        "epochs": epochs,
        "batch_size": batch_size,
        "validation_split": validation_split,
        **hyperparams
    }
    
    metadata = {
        "model_name": "tensorflow",
        "hyperparameters": all_hyperparams,
        "accuracy": float(accuracy),
        "timestamp": datetime.now().isoformat(),
        "filepath": filepath,
        "training_history": {
            "loss": [float(x) for x in history.history.get("loss", [])],
            "accuracy": [float(x) for x in history.history.get("accuracy", [])],
            "val_loss": [float(x) for x in history.history.get("val_loss", [])] if "val_loss" in history.history else None,
            "val_accuracy": [float(x) for x in history.history.get("val_accuracy", [])] if "val_accuracy" in history.history else None,
        }
    }
    
    metadata_path = filepath.replace(".keras", "_metadata.json").replace(".h5", "_metadata.json")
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


