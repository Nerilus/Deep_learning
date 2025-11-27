"""
Gestionnaire pour le modèle TensorFlow (CNN - Convolutional Neural Network).

Ce handler encapsule toutes les opérations liées à TensorFlow/Keras :
- Création du modèle avec architecture CNN (2D)
- Entraînement avec historique
- Évaluation des performances
- Sauvegarde/chargement du modèle
- Ré-entraînement avec nouveaux hyperparamètres

TensorFlow/Keras : Deep Learning
- Réseau de neurones Convolutif (CNN)
- Reshape automatique de l'entrée 1D vers 2D
- Couches de Convolution pour extraire les traits
- Pooling pour réduire la dimensionnalité
- Softmax en sortie pour classification multi-classes
"""
# from __future__ import annotations
from __future__ import annotations

# os : pour créer dossiers
import os
# json : pour métadonnées
import json
# datetime : pour timestamp
from datetime import datetime
# Type hints
from typing import Optional, Tuple, Dict, Any

# numpy : pour manipulation arrays
import numpy as np
# tensorflow : framework deep learning
import tensorflow as tf
# accuracy_score : métrique d'évaluation
from sklearn.metrics import accuracy_score

# Dictionnaire de l'architecture par défaut (CNN)
DEFAULT_ARCHITECTURE = {
    # filters : nombre de filtres de convolution (nombre de "caractéristiques" cherchées)
    # [32, 64] : 32 filtres couche 1, 64 filtres couche 2
    "filters": [32, 64],
    # kernel_size : taille de la fenêtre de convolution (3x3 pixels)
    "kernel_size": (3, 3),
    # pool_size : taille de la fenêtre de pooling (réduction par 2)
    "pool_size": (2, 2),
    # dense_units : neurones dans la couche dense après les convolutions
    "dense_units": 128,
    # dropout_rate : pour éviter le surapprentissage
    "dropout_rate": 0.5,
    "activation": "relu",
    "output_activation": "softmax",
    "optimizer": "adam",
    "loss": "sparse_categorical_crossentropy",
    "metrics": ["accuracy"],
}


def create_model(input_shape: int = 784, num_classes: int = 10, **overrides) -> tf.keras.Model:
    """
    Crée et compile un réseau CNN TensorFlow.
    
    Gère automatiquement la conversion 1D -> 2D via une couche Reshape.
    
    Args:
        input_shape : Taille de l'entrée 1D (784)
        num_classes : Nombre de classes (10)
        **overrides : Paramètres d'architecture personnalisés
    
    Returns:
        tf.keras.Model : Modèle CNN compilé
    """
    # Copie l'architecture par défaut
    config = DEFAULT_ARCHITECTURE.copy()
    # Met à jour avec les overrides
    config.update(overrides)

    model = tf.keras.Sequential()
    
    # 1. Couche d'entrée (reçoit 784 valeurs)
    model.add(tf.keras.layers.InputLayer(input_shape=(input_shape,)))
    
    # 2. Couche RESHAPE : Transforme le vecteur 1D en image 2D (28x28x1)
    # C'est ici que la magie opère pour passer du "Monde Scikit-Learn" au "Monde CNN"
    model.add(tf.keras.layers.Reshape((28, 28, 1)))

    # 3. Couches de Convolution et Pooling
    # Première couche de convolution
    model.add(tf.keras.layers.Conv2D(
        filters=config["filters"][0],
        kernel_size=config["kernel_size"],
        activation=config["activation"],
        padding='valid' # Changé en valid pour réduire la dimension (28->26)
    ))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=config["pool_size"]))
    
    # Deuxième couche de convolution
    if len(config["filters"]) > 1:
        model.add(tf.keras.layers.Conv2D(
            filters=config["filters"][1],
            kernel_size=config["kernel_size"],
            activation=config["activation"],
            padding='valid'
        ))
        model.add(tf.keras.layers.MaxPooling2D(pool_size=config["pool_size"]))

    # 4. Aplatissement pour passer aux couches denses
    model.add(tf.keras.layers.Flatten())
    
    # 5. Couches Denses (Classifieur final)
    model.add(tf.keras.layers.Dense(config["dense_units"], activation=config["activation"]))
    model.add(tf.keras.layers.Dropout(config["dropout_rate"]))

    # 6. Sortie
    model.add(tf.keras.layers.Dense(num_classes, activation=config["output_activation"]))

    # Compile le modèle
    model.compile(
        optimizer=config["optimizer"],
        loss=config["loss"],
        metrics=config["metrics"],
    )
    
    # AFFICHER LE RESUME DE L'ARCHITECTURE POUR LE CHEF
    print("\n" + "="*50)
    print("ARCHITECTURE DETAILLEE DU MODELE (RESUME)")
    print("="*50)
    model.summary()
    print("="*50 + "\n")
    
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
    """
    Entraîne le réseau TensorFlow et retourne le modèle et l'historique.
    """
    validation_data = (X_val, y_val) if X_val is not None else None
    
    # Callback pour arrêter si l'apprentissage stagne (Early Stopping)
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )
    
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        verbose=0,
        callbacks=[early_stopping] # Ajout de l'arrêt automatique
    )
    return model, history


def evaluate_model(model: tf.keras.Model, X_test, y_test) -> Tuple[float, np.ndarray]:
    """
    Évalue le réseau sur les données de test.
    """
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy, y_pred


def save_model(model: tf.keras.Model, filepath: str) -> None:
    """
    Sauvegarde du modèle TensorFlow (.keras).
    """
    model.save(filepath)


def load_model(filepath: str) -> tf.keras.Model:
    """
    Chargement d'un modèle TensorFlow.
    """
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
    """
    n_val = int(len(X_train) * validation_split)
    X_val = X_train[:n_val]
    y_val = y_train[:n_val]
    X_train_fit = X_train[n_val:]
    y_train_fit = y_train[n_val:]
    
    # Filtre les hyperparamètres spécifiques à l'entraînement
    train_params = ["epochs", "batch_size", "validation_split"]
    model_params = {k: v for k, v in hyperparams.items() if k not in train_params}
    
    model = create_model(
        input_shape=input_shape,
        num_classes=num_classes,
        **model_params
    )
    
    model, history = train_model(
        model,
        X_train_fit,
        y_train_fit,
        X_val=X_val,
        y_val=y_val,
        epochs=epochs,
        batch_size=batch_size
    )
    
    accuracy, y_pred = evaluate_model(model, X_test, y_test)
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    save_model(model, filepath)
    
    all_hyperparams = {
        "input_shape": input_shape,
        "num_classes": num_classes,
        "epochs": epochs,
        "batch_size": batch_size,
        "validation_split": validation_split,
        **hyperparams
    }
    
    metadata = {
        "model_name": "tensorflow_cnn", # Changé le nom pour indiquer CNN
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
    
    print(f"[OK] Modèle CNN sauvegardé: {filepath}")
    print(f"[OK] Accuracy: {accuracy:.4f}")
    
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
