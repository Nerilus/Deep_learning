"""
Gestionnaire pour le modèle TensorFlow (réseau dense).

Ce handler encapsule toutes les opérations liées à TensorFlow/Keras :
- Création du modèle avec architecture configurable
- Entraînement avec historique
- Évaluation des performances
- Sauvegarde/chargement du modèle
- Ré-entraînement avec nouveaux hyperparamètres

TensorFlow/Keras : Deep Learning
- Réseau de neurones dense (fully connected)
- Plusieurs couches avec activation ReLU
- Dropout pour éviter surapprentissage
- Softmax en sortie pour classification multi-classes
- Bonne confiance (90.8% dans ce projet)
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

# Dictionnaire de l'architecture par défaut
DEFAULT_ARCHITECTURE = {
    # hidden_layers : liste des tailles des couches cachées
    # [512, 256] : première couche 512 neurones, deuxième 256
    # Pourquoi ces tailles ? Diminution progressive (512 → 256)
    # Alternative : [256, 128] (plus petit, plus rapide), [1024, 512, 256] (plus grand, plus lent)
    # Choix : [512, 256] bon compromis performance/temps
    "hidden_layers": [512, 256],
    # dropout_rate : proportion de neurones désactivés pendant entraînement
    # 0.3 = 30% des neurones désactivés aléatoirement
    # Pourquoi dropout ? Évite surapprentissage (overfitting)
    # Alternative : 0.0 (pas de dropout), 0.5 (plus de régularisation)
    # Choix : 0.3 bon compromis
    "dropout_rate": 0.3,
    # activation : fonction d'activation des couches cachées
    # "relu" : Rectified Linear Unit, standard pour couches cachées
    # Pourquoi ReLU ? Simple, efficace, évite problème de gradient qui disparaît
    # Alternative : "tanh", "sigmoid", mais ReLU est standard
    "activation": "relu",
    # output_activation : fonction d'activation de la couche de sortie
    # "softmax" : convertit les sorties en probabilités (somme = 1)
    # Pourquoi softmax ? Standard pour classification multi-classes
    # Alternative : "sigmoid" (pour binaire), mais softmax pour 10 classes
    "output_activation": "softmax",
    # optimizer : algorithme d'optimisation
    # "adam" : Adaptive Moment Estimation, bon pour la plupart des cas
    # Pourquoi Adam ? Converge rapidement, adapte le learning rate automatiquement
    # Alternative : "sgd" (plus simple), "rmsprop" (similaire à Adam)
    # Choix : Adam car efficace et robuste
    "optimizer": "adam",
    # loss : fonction de perte
    # "sparse_categorical_crossentropy" : pour labels entiers (0-9)
    # Pourquoi sparse ? Plus efficace que categorical_crossentropy (pas besoin de one-hot)
    # Alternative : "categorical_crossentropy" (avec one-hot encoding)
    # Choix : sparse car plus simple (labels déjà entiers)
    "loss": "sparse_categorical_crossentropy",
    # metrics : métriques à suivre pendant entraînement
    # ["accuracy"] : suit l'accuracy à chaque époque
    # Pourquoi liste ? Permet plusieurs métriques si besoin
    "metrics": ["accuracy"],
}


def create_model(input_shape: int = 784, num_classes: int = 10, **overrides) -> tf.keras.Model:
    """
    Crée et compile un réseau dense TensorFlow.
    
    Args:
        input_shape : Taille de l'entrée (784 pour images 28x28)
        num_classes : Nombre de classes (10 pour chiffres 0-9)
        **overrides : Paramètres d'architecture personnalisés
            Exemple : hidden_layers=[512, 256, 128], dropout_rate=0.4
    
    Returns:
        tf.keras.Model : Modèle compilé, prêt à être entraîné
    
    Architecture :
    - InputLayer : reçoit les 784 valeurs (image aplatie)
    - Couches Dense : transformations linéaires + activation
    - Dropout : régularisation
    - Dense finale : 10 neurones (une par classe) + softmax
    """
    # Copie l'architecture par défaut
    config = DEFAULT_ARCHITECTURE.copy()
    # Met à jour avec les overrides
    config.update(overrides)

    # Crée un modèle séquentiel (couches empilées linéairement)
    # Sequential : modèle simple, couches dans l'ordre
    # Alternative : Functional API (plus flexible mais plus complexe)
    # Choix : Sequential car architecture simple (linéaire)
    model = tf.keras.Sequential()
    
    # Ajoute la couche d'entrée
    # InputLayer : définit la forme d'entrée (784 valeurs)
    # input_shape=(input_shape,) : tuple avec une dimension (784,)
    # Pourquoi tuple ? Keras attend un tuple pour la forme
    model.add(tf.keras.layers.InputLayer(input_shape=(input_shape,)))

    # Ajoute les couches cachées (une par élément de hidden_layers)
    # Pourquoi boucle ? Permet nombre variable de couches
    for units in config["hidden_layers"]:
        # Dense : couche fully connected (tous les neurones connectés)
        # units : nombre de neurones dans cette couche
        # activation : fonction d'activation (ReLU par défaut)
        model.add(tf.keras.layers.Dense(units, activation=config["activation"]))
        
        # Dropout : désactive aléatoirement des neurones pendant entraînement
        # dropout_rate : proportion de neurones désactivés (0.3 = 30%)
        # Pourquoi après Dense ? Applique dropout après activation
        # Note : Dropout désactivé en mode inference (prédiction)
        model.add(tf.keras.layers.Dropout(config["dropout_rate"]))

    # Ajoute la couche de sortie
    # num_classes : 10 neurones (un par chiffre 0-9)
    # activation="softmax" : convertit en probabilités (somme = 1)
    model.add(tf.keras.layers.Dense(num_classes, activation=config["output_activation"]))

    # Compile le modèle (configure l'entraînement)
    # optimizer : algorithme d'optimisation (Adam)
    # loss : fonction de perte (sparse_categorical_crossentropy)
    # metrics : métriques à suivre (accuracy)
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
    """
    Entraîne le réseau TensorFlow et retourne le modèle et l'historique.
    
    Args:
        model : Modèle compilé (créé par create_model())
        X_train : Features d'entraînement
        y_train : Labels d'entraînement
        X_val, y_val : Données de validation (optionnel)
        epochs : Nombre d'époques (passages complets sur les données)
        batch_size : Taille du batch (nombre d'échantillons par itération)
    
    Returns:
        Tuple : (modèle entraîné, historique d'entraînement)
            history contient : loss, accuracy, val_loss, val_accuracy par époque
    
    Pourquoi retourner history ?
    - Permet de visualiser la courbe d'apprentissage
    - Utile pour détecter surapprentissage (overfitting)
    - Alternative : Ne pas retourner, mais history est très utile
    """
    # Prépare les données de validation si fournies
    # validation_data : tuple (X_val, y_val) ou None
    # Pourquoi tuple ? Format attendu par Keras
    validation_data = (X_val, y_val) if X_val is not None else None
    
    # .fit() : entraîne le modèle
    # X_train, y_train : données d'entraînement
    # epochs : nombre de passages complets
    # batch_size : taille du batch (128 = traite 128 échantillons à la fois)
    # validation_data : données de validation (pour suivre performance)
    # verbose=0 : pas d'affichage pendant entraînement (silencieux)
    # Pourquoi verbose=0 ? On gère l'affichage nous-mêmes
    # Alternative : verbose=1 (barre de progression), verbose=2 (une ligne par époque)
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        verbose=0,
    )
    # Retourne le modèle (modifié in-place) et l'historique
    return model, history


def evaluate_model(model: tf.keras.Model, X_test, y_test) -> Tuple[float, np.ndarray]:
    """
    Évalue le réseau sur les données de test.
    
    Args:
        model : Modèle entraîné
        X_test : Features de test
        y_test : Labels de test
    
    Returns:
        Tuple[float, np.ndarray] : (accuracy, prédictions)
    
    Note : TensorFlow retourne des probabilités, on prend l'argmax pour la classe
    """
    # .predict() : fait les prédictions (retourne probabilités pour chaque classe)
    # verbose=0 : pas d'affichage
    y_pred_proba = model.predict(X_test, verbose=0)
    # np.argmax() : trouve l'indice de la probabilité maximale (la classe prédite)
    # axis=1 : argmax sur chaque ligne (chaque échantillon)
    # Exemple : [0.1, 0.8, 0.1, ...] → argmax = 1 (classe 1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    # Calcule l'accuracy en comparant avec les vraies valeurs
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy, y_pred


def save_model(model: tf.keras.Model, filepath: str) -> None:
    """
    Sauvegarde du modèle TensorFlow (.keras/.h5).
    
    Args:
        model : Modèle entraîné
        filepath : Chemin du fichier (.keras ou .h5)
    
    Note : .save() sauvegarde architecture + poids + optimiseur
    """
    # .save() : sauvegarde complète du modèle
    # Sauvegarde : architecture, poids, optimiseur, métriques
    # Format .keras : format moderne TensorFlow 2.x
    # Alternative : .h5 (ancien format), mais .keras recommandé
    model.save(filepath)


def load_model(filepath: str) -> tf.keras.Model:
    """
    Chargement d'un modèle TensorFlow.
    
    Args:
        filepath : Chemin du fichier .keras ou .h5
    
    Returns:
        tf.keras.Model : Modèle chargé, prêt pour prédictions
    """
    # tf.keras.models.load_model() : charge le modèle complet
    # Restaure : architecture, poids, optimiseur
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
        X_train, y_train : Données d'entraînement
        X_test, y_test : Données de test
        filepath : Chemin de sauvegarde
        input_shape : Taille entrée (784 pour 28x28)
        num_classes : Nombre classes (10 pour 0-9)
        epochs : Nombre d'époques
        batch_size : Taille batch
        validation_split : Proportion pour validation (0.2 = 20%)
        **hyperparams : Hyperparamètres architecture
            Exemple : hidden_layers=[512, 256, 128], dropout_rate=0.4
    
    Returns:
        Tuple : (modèle entraîné, accuracy, chemin fichier)
    """
    # Séparer les données de validation depuis X_train
    # n_val : nombre d'échantillons pour validation
    # int() : convertit en entier (tronque)
    # Pourquoi depuis X_train ? On veut garder X_test pour évaluation finale
    n_val = int(len(X_train) * validation_split)
    # Prend les n_val premiers pour validation
    X_val = X_train[:n_val]
    y_val = y_train[:n_val]
    # Prend le reste pour entraînement
    X_train_fit = X_train[n_val:]
    y_train_fit = y_train[n_val:]
    
    # Créer le modèle avec nouveaux hyperparamètres
    # Filtre les hyperparams pour exclure epochs, batch_size, validation_split
    # (ceux-ci sont passés séparément à train_model)
    model = create_model(
        input_shape=input_shape,
        num_classes=num_classes,
        # Dict comprehension : filtre les hyperparams
        # Exclut "epochs", "batch_size", "validation_split" car ce sont des paramètres d'entraînement
        # Pas des paramètres d'architecture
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
    
    # Créer le dossier
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Sauvegarder le modèle
    save_model(model, filepath)
    
    # Préparer tous les hyperparamètres (architecture + entraînement)
    all_hyperparams = {
        "input_shape": input_shape,
        "num_classes": num_classes,
        "epochs": epochs,
        "batch_size": batch_size,
        "validation_split": validation_split,
        # Ajoute les hyperparams d'architecture
        **hyperparams
    }
    
    # Sauvegarder métadonnées
    metadata = {
        "model_name": "tensorflow",
        "hyperparameters": all_hyperparams,
        "accuracy": float(accuracy),
        "timestamp": datetime.now().isoformat(),
        "filepath": filepath,
        # Sauvegarde l'historique d'entraînement (courbes d'apprentissage)
        "training_history": {
            # history.history : dictionnaire avec métriques par époque
            # "loss" : liste des pertes par époque
            # Convertit en float pour JSON (peut être numpy float)
            "loss": [float(x) for x in history.history.get("loss", [])],
            "accuracy": [float(x) for x in history.history.get("accuracy", [])],
            # val_loss : perte sur validation (si validation_data fourni)
            # None si pas de validation
            "val_loss": [float(x) for x in history.history.get("val_loss", [])] if "val_loss" in history.history else None,
            "val_accuracy": [float(x) for x in history.history.get("val_accuracy", [])] if "val_accuracy" in history.history else None,
        }
    }
    
    # Chemin des métadonnées
    # Remplace .keras ou .h5 par _metadata.json
    metadata_path = filepath.replace(".keras", "_metadata.json").replace(".h5", "_metadata.json")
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
