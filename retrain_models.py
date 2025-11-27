"""
Script de ré-entraînement des modèles avec nouveaux hyperparamètres
Utilise les handlers spécialisés pour créer, entraîner et sauvegarder les modèles
"""
import os
import json
import numpy as np
import pickle
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from config_paths import (
    DATASET_DIR, MODELS_DIR, PLOTS_DIR,
    X_SPECIFIC_PATH, Y_SPECIFIC_PATH,
    SAMPLES_DIR,
    ensure_directories
)
from model_handlers import get_model_handler

def save_dataset_samples(
    X: np.ndarray,
    y: np.ndarray,
    samples_per_class: int = 5,
    output_dir: str = SAMPLES_DIR,
    sample_scale: int = 10
) -> None:
    """
    Sauvegarde quelques échantillons du dataset sous forme d'images PNG.

    Les fichiers sont organisés par classe (./samples/0, ./samples/1, ...).
    Cette fonction est exécutée sur l'hôte pour permettre des tests rapides
    via le serveur web sans dépendre d'un volume Docker.
    """
    if samples_per_class <= 0:
        return

    unique_labels = np.unique(y)
    os.makedirs(output_dir, exist_ok=True)

    saved_counts = {int(label): 0 for label in unique_labels}

    # Nettoyer les dossiers existants pour éviter de mélanger les versions
    for label in unique_labels:
        label_dir = os.path.join(output_dir, str(int(label)))
        os.makedirs(label_dir, exist_ok=True)
        for filename in os.listdir(label_dir):
            if filename.lower().endswith(".png"):
                try:
                    os.remove(os.path.join(label_dir, filename))
                except OSError:
                    pass

    total_needed = samples_per_class * len(unique_labels)
    saved_total = 0

    for image, label in zip(X, y):
        label = int(label)
        if saved_counts[label] >= samples_per_class:
            continue

        try:
            image_2d = image.reshape(28, 28)
        except ValueError:
            # Si les données ne correspondent pas à 28x28, on saute l'échantillon
            continue

        # Remettre les pixels sur une plage 0-255 pour la sauvegarde PNG
        image_2d = np.clip(image_2d, 0, 1)
        image_uint8 = (image_2d * 255).astype(np.uint8)

        label_dir = os.path.join(output_dir, str(label))
        filename = os.path.join(label_dir, f"sample_{saved_counts[label] + 1}.png")

        pil_image = Image.fromarray(image_uint8, mode='L')
        if sample_scale > 1:
            target_size = (28 * sample_scale, 28 * sample_scale)
            pil_image = pil_image.resize(target_size, resample=Image.BILINEAR)

        pil_image.save(filename)

        saved_counts[label] += 1
        saved_total += 1

        if saved_total >= total_needed:
            break

    print(f"[OK] {saved_total} échantillons sauvegardés dans {output_dir}")

def load_training_data():
    """Charge les données d'entraînement"""
    print("="*60)
    print("CHARGEMENT DES DONNEES D'ENTRAINEMENT")
    print("="*60)
    
    # Essayer de charger les données spécifiques
    if os.path.exists(X_SPECIFIC_PATH) and os.path.exists(Y_SPECIFIC_PATH):
        X = np.load(X_SPECIFIC_PATH)
        y = np.load(Y_SPECIFIC_PATH)
        print(f"[OK] Donnees chargees: {X.shape}, {y.shape}")
        return X, y
    
    # Sinon, essayer de charger depuis MNIST
    try:
        from tensorflow.keras.datasets import mnist
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        X = np.concatenate([X_train, X_test], axis=0)
        y = np.concatenate([y_train, y_test], axis=0)
        
        # Normaliser et aplatir
        X = X.astype('float32') / 255.0
        X = X.reshape(-1, 784)
        
        print(f"[OK] Donnees MNIST chargees: {X.shape}, {y.shape}")
        return X, y
    except ImportError:
        print("[ERREUR] TensorFlow non disponible et donnees specifiques non trouvees")
        print("[INFO] Generation de donnees aleatoires pour test...")
        np.random.seed(42)
        X = np.random.rand(5000, 784)
        y = np.random.randint(0, 10, 5000)
        return X, y

def load_hyperparameters(config_path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """
    Charge les hyperparamètres depuis un fichier JSON ou utilise les valeurs par défaut
    
    Args:
        config_path: Chemin vers le fichier JSON de configuration
        
    Returns:
        Dictionnaire des hyperparamètres par modèle
    """
    if config_path and os.path.exists(config_path):
        print(f"\n[INFO] Chargement des hyperparamètres depuis: {config_path}")
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    # Hyperparamètres par défaut (améliorés)
    default_hyperparams = {
        "logistic_regression": {
            "random_state": 42,
            "max_iter": 2000,
            "solver": "lbfgs",
            "multi_class": "auto",
            "C": 1.0
        },
        "random_forest": {
            "n_estimators": 200,
            "random_state": 42,
            "max_depth": 20,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "n_jobs": -1
        },
        "svm": {
            "random_state": 42,
            "kernel": "rbf",
            "C": 10.0,
            "gamma": "scale",
            "probability": True
        },
        "tensorflow": {
            "filters": [8, 16],
            "kernel_size": [3, 3],
            "pool_size": [2, 2],
            "dense_units": 100,
            "dropout_rate": 0.5,
            "activation": "relu",
            "output_activation": "softmax",
            "optimizer": "adam",
            "loss": "sparse_categorical_crossentropy",
            "metrics": ["accuracy"],
            "epochs": 100,
            "batch_size": 128,
            "validation_split": 0.2
        }
    }
    
    print("\n[INFO] Utilisation des hyperparamètres par défaut")
    return default_hyperparams

def train_model_with_handler(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    hyperparams: Dict[str, Any]
) -> Tuple[Any, float, Dict[str, Any]]:
    """
    Entraîne un modèle en utilisant son handler spécialisé
    
    Args:
        model_name: Nom du modèle
        X_train, y_train: Données d'entraînement
        X_test, y_test: Données de test
        hyperparams: Hyperparamètres spécifiques au modèle
        
    Returns:
        Tuple (modèle, accuracy, métriques)
    """
    print(f"\n{'='*60}")
    print(f"ENTRAINEMENT: {model_name.upper()}")
    print(f"{'='*60}")
    
    try:
        handler = get_model_handler(model_name)
        
        # Créer le modèle avec les hyperparamètres
        if model_name == "tensorflow":
            model = handler.create_model(
                input_shape=784,
                num_classes=10,
                **{k: v for k, v in hyperparams.items() if k not in ["epochs", "batch_size", "validation_split"]}
            )
        else:
            model = handler.create_model(**hyperparams)
        
        print(f"[INFO] Hyperparamètres utilisés: {hyperparams}")
        
        # Entraîner le modèle
        if model_name == "tensorflow":
            epochs = hyperparams.get("epochs", 50)
            batch_size = hyperparams.get("batch_size", 128)
            validation_split = hyperparams.get("validation_split", 0.2)
            
            # Diviser les données pour la validation
            n_val = int(len(X_train) * validation_split)
            X_val = X_train[:n_val]
            y_val = y_train[:n_val]
            X_train_fit = X_train[n_val:]
            y_train_fit = y_train[n_val:]
            
            model, history = handler.train_model(
                model,
                X_train_fit,
                y_train_fit,
                X_val=X_val,
                y_val=y_val,
                epochs=epochs,
                batch_size=batch_size
            )
        else:
            model = handler.train_model(model, X_train, y_train)
            history = None
        
        # Évaluer le modèle
        accuracy, y_pred = handler.evaluate_model(model, X_test, y_test)
        
        print(f"[OK] Accuracy: {accuracy:.4f}")
        
        # Métriques supplémentaires
        metrics = {
            "accuracy": accuracy,
            "predictions": y_pred
        }
        
        if history is not None:
            metrics["history"] = history.history
        
        return model, accuracy, metrics
        
    except Exception as e:
        print(f"[ERREUR] Erreur lors de l'entraînement: {e}")
        raise

def save_retrained_model(
    model_name: str,
    model: Any,
    hyperparams: Dict[str, Any],
    accuracy: float,
    version_suffix: Optional[str] = None
) -> str:
    """
    Sauvegarde un modèle ré-entraîné avec versioning
    
    Args:
        model_name: Nom du modèle
        model: Modèle entraîné
        hyperparams: Hyperparamètres utilisés
        accuracy: Performance du modèle
        version_suffix: Suffixe optionnel pour la version
        
    Returns:
        Chemin du fichier sauvegardé
    """
    ensure_directories()
    
    # Générer un suffixe de version
    if version_suffix is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        version_suffix = f"retrained_{timestamp}"
    
    # Obtenir le handler pour la sauvegarde
    handler = get_model_handler(model_name)
    
    # Déterminer l'extension du fichier
    if model_name == "tensorflow":
        filename = f"{model_name}_{version_suffix}.keras"
    else:
        filename = f"{model_name}_{version_suffix}.pkl"
    
    filepath = os.path.join(MODELS_DIR, filename)
    
    # Sauvegarder le modèle
    handler.save_model(model, filepath)
    print(f"[OK] Modèle sauvegardé: {filepath}")
    
    # Sauvegarder les métadonnées (hyperparamètres et performance)
    metadata = {
        "model_name": model_name,
        "hyperparameters": hyperparams,
        "accuracy": float(accuracy),
        "timestamp": datetime.now().isoformat(),
        "version": version_suffix
    }
    
    metadata_path = filepath.replace(".pkl", "_metadata.json").replace(".keras", "_metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[OK] Métadonnées sauvegardées: {metadata_path}")
    
    return filepath

def compare_with_existing_models(
    model_name: str,
    new_accuracy: float,
    models_dir: str = MODELS_DIR
) -> Optional[float]:
    """
    Compare la performance du nouveau modèle avec les modèles existants
    
    Args:
        model_name: Nom du modèle
        new_accuracy: Accuracy du nouveau modèle
        models_dir: Dossier contenant les modèles
        
    Returns:
        Accuracy du meilleur modèle existant (ou None si aucun)
    """
    # Chercher les modèles existants
    existing_files = []
    for filename in os.listdir(models_dir):
        if model_name in filename.lower() and (
            filename.endswith(".pkl") or filename.endswith(".keras")
        ):
            existing_files.append(filename)
    
    if not existing_files:
        print(f"[INFO] Aucun modèle existant trouvé pour {model_name}")
        return None
    
    # Essayer de charger les métadonnées pour obtenir l'accuracy
    best_existing_accuracy = None
    
    for filename in existing_files:
        metadata_path = filename.replace(".pkl", "_metadata.json").replace(".keras", "_metadata.json")
        metadata_path = os.path.join(models_dir, metadata_path)
        
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                    existing_acc = metadata.get("accuracy", None)
                    if existing_acc is not None:
                        if best_existing_accuracy is None or existing_acc > best_existing_accuracy:
                            best_existing_accuracy = existing_acc
            except:
                pass
    
    if best_existing_accuracy is not None:
        improvement = new_accuracy - best_existing_accuracy
        print(f"\n[COMPARAISON] {model_name}:")
        print(f"  Ancien meilleur: {best_existing_accuracy:.4f}")
        print(f"  Nouveau:         {new_accuracy:.4f}")
        print(f"  Amélioration:    {improvement:+.4f} ({improvement*100:+.2f}%)")
        
        if improvement > 0:
            print(f"  ✓ Nouveau modèle meilleur!")
        else:
            print(f"  ⚠ Nouveau modèle moins performant")
    
    return best_existing_accuracy

def retrain_all_models(
    config_path: Optional[str] = None,
    models_to_train: Optional[list] = None,
    version_suffix: Optional[str] = None,
    samples_per_class: int = 5,
    sample_scale: int = 10
) -> Dict[str, Any]:
    """
    Ré-entraîne tous les modèles avec de nouveaux hyperparamètres
    
    Args:
        config_path: Chemin vers le fichier JSON de configuration
        models_to_train: Liste des modèles à entraîner (None = tous)
        version_suffix: Suffixe optionnel pour la version
        
    Returns:
        Dictionnaire des résultats
    """
    print("="*80)
    print("RE-ENTRAINEMENT DES MODELES AVEC NOUVEAUX HYPERPARAMETRES")
    print("="*80)
    
    # Créer les dossiers nécessaires
    ensure_directories()
    
    # Charger les données
    X, y = load_training_data()
    
    # Diviser les données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n[INFO] Données d'entraînement: {X_train.shape}")
    print(f"[INFO] Données de test: {X_test.shape}")
    
    # Sauvegarder quelques échantillons pour le serveur web
    save_dataset_samples(
        X_test,
        y_test,
        samples_per_class=samples_per_class,
        sample_scale=max(1, sample_scale)
    )

    # Normaliser les données
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Sauvegarder le scaler
    scaler_path = os.path.join(MODELS_DIR, f"scaler_{version_suffix or 'retrained'}.pkl")
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"\n[OK] Scaler sauvegardé: {scaler_path}")
    
    # Charger les hyperparamètres
    hyperparams_all = load_hyperparameters(config_path)
    
    # Déterminer quels modèles entraîner
    if models_to_train is None:
        models_to_train = list(hyperparams_all.keys())
    
    results = {}
    
    # Entraîner chaque modèle
    for model_name in models_to_train:
        if model_name not in hyperparams_all:
            print(f"\n[ATTENTION] Hyperparamètres non trouvés pour {model_name}, utilisation des valeurs par défaut")
            continue
        
        try:
            hyperparams = hyperparams_all[model_name]
            
            # Entraîner le modèle
            model, accuracy, metrics = train_model_with_handler(
                model_name,
                X_train_scaled,
                y_train,
                X_test_scaled,
                y_test,
                hyperparams
            )
            
            # Sauvegarder le modèle
            model_path = save_retrained_model(
                model_name,
                model,
                hyperparams,
                accuracy,
                version_suffix
            )
            
            # Comparer avec les modèles existants
            compare_with_existing_models(model_name, accuracy)
            
            results[model_name] = {
                "accuracy": accuracy,
                "model_path": model_path,
                "hyperparameters": hyperparams,
                "metrics": metrics
            }
            
        except Exception as e:
            print(f"\n[ERREUR] Échec de l'entraînement pour {model_name}: {e}")
            results[model_name] = {
                "error": str(e)
            }
    
    # Résumé final
    print("\n" + "="*80)
    print("RESUME FINAL")
    print("="*80)
    
    for model_name, result in results.items():
        if "error" not in result:
            print(f"{model_name}: Accuracy = {result['accuracy']:.4f}")
        else:
            print(f"{model_name}: ERREUR - {result['error']}")
    
    best_model = max(
        [k for k, v in results.items() if "error" not in v],
        key=lambda x: results[x]["accuracy"],
        default=None
    )
    
    if best_model:
        print(f"\nMeilleur modèle: {best_model} (Accuracy: {results[best_model]['accuracy']:.4f})")
    
    return results

def main():
    """Fonction principale"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Ré-entraîner les modèles avec de nouveaux hyperparamètres"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Chemin vers le fichier JSON de configuration des hyperparamètres"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        choices=["logistic_regression", "random_forest", "svm", "tensorflow"],
        help="Modèles spécifiques à entraîner (par défaut: tous)"
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Suffixe de version pour les modèles sauvegardés"
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=5,
        help="Nombre d'échantillons par classe à sauvegarder en PNG (défaut: 5)"
    )
    parser.add_argument(
        "--sample-scale",
        type=int,
        default=10,
        help="Facteur d'agrandissement des PNG (défaut: 10 => 280x280)"
    )
    
    args = parser.parse_args()
    
    retrain_all_models(
        config_path=args.config,
        models_to_train=args.models,
        version_suffix=args.version,
        samples_per_class=max(0, args.samples_per_class),
        sample_scale=max(1, args.sample_scale)
    )

if __name__ == "__main__":
    main()

