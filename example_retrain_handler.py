"""
Exemple d'utilisation des fonctions retrain_and_save dans les handlers spécialisés.

Ce script montre comment ré-entraîner et sauvegarder des modèles avec de nouveaux
hyperparamètres en utilisant directement les handlers.
"""
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config_paths import MODELS_DIR, DATASET_DIR, X_SPECIFIC_PATH, Y_SPECIFIC_PATH, ensure_directories
from model_handlers import (
    logistic_regression_handler,
    random_forest_handler,
    svm_handler,
    tensorflow_handler
)


def load_data():
    """Charge les données d'entraînement"""
    ensure_directories()
    
    if os.path.exists(X_SPECIFIC_PATH) and os.path.exists(Y_SPECIFIC_PATH):
        X = np.load(X_SPECIFIC_PATH)
        y = np.load(Y_SPECIFIC_PATH)
        print(f"[OK] Données chargées: {X.shape}, {y.shape}")
        return X, y
    
    # Sinon, utiliser MNIST
    try:
        from tensorflow.keras.datasets import mnist
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        X = np.concatenate([X_train, X_test], axis=0)
        y = np.concatenate([y_train, y_test], axis=0)
        
        X = X.astype('float32') / 255.0
        X = X.reshape(-1, 784)
        
        print(f"[OK] Données MNIST chargées: {X.shape}, {y.shape}")
        return X, y
    except ImportError:
        print("[ERREUR] TensorFlow non disponible")
        return None, None


def example_logistic_regression():
    """Exemple: Ré-entraîner une régression logistique avec nouveaux hyperparamètres"""
    print("\n" + "="*60)
    print("EXEMPLE: Régression Logistique")
    print("="*60)
    
    X, y = load_data()
    if X is None:
        return
    
    # Diviser les données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Normaliser
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Ré-entraîner avec de nouveaux hyperparamètres
    filepath = os.path.join(MODELS_DIR, "logistic_regression_custom.pkl")
    
    model, accuracy, saved_path = logistic_regression_handler.retrain_and_save(
        X_train_scaled,
        y_train,
        X_test_scaled,
        y_test,
        filepath,
        C=10.0,  # Nouveau hyperparamètre
        max_iter=2000,  # Nouveau hyperparamètre
        solver="lbfgs"
    )
    
    print(f"\nRésultat: Accuracy = {accuracy:.4f}")
    print(f"Modèle sauvegardé: {saved_path}")


def example_random_forest():
    """Exemple: Ré-entraîner un Random Forest avec nouveaux hyperparamètres"""
    print("\n" + "="*60)
    print("EXEMPLE: Random Forest")
    print("="*60)
    
    X, y = load_data()
    if X is None:
        return
    
    # Diviser les données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Normaliser
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Ré-entraîner avec de nouveaux hyperparamètres
    filepath = os.path.join(MODELS_DIR, "random_forest_custom.pkl")
    
    model, accuracy, saved_path = random_forest_handler.retrain_and_save(
        X_train_scaled,
        y_train,
        X_test_scaled,
        y_test,
        filepath,
        n_estimators=300,  # Nouveau hyperparamètre
        max_depth=25,  # Nouveau hyperparamètre
        min_samples_split=3
    )
    
    print(f"\nRésultat: Accuracy = {accuracy:.4f}")
    print(f"Modèle sauvegardé: {saved_path}")


def example_svm():
    """Exemple: Ré-entraîner un SVM avec nouveaux hyperparamètres"""
    print("\n" + "="*60)
    print("EXEMPLE: SVM")
    print("="*60)
    
    X, y = load_data()
    if X is None:
        return
    
    # Diviser les données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Normaliser
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Utiliser un sous-échantillon pour SVM (peut être lent)
    n_samples = min(5000, len(X_train_scaled))
    indices = np.random.choice(len(X_train_scaled), n_samples, replace=False)
    X_train_subset = X_train_scaled[indices]
    y_train_subset = y_train[indices]
    
    # Ré-entraîner avec de nouveaux hyperparamètres
    filepath = os.path.join(MODELS_DIR, "svm_custom.pkl")
    
    model, accuracy, saved_path = svm_handler.retrain_and_save(
        X_train_subset,
        y_train_subset,
        X_test_scaled,
        y_test,
        filepath,
        C=100.0,  # Nouveau hyperparamètre
        gamma="scale",
        kernel="rbf"
    )
    
    print(f"\nRésultat: Accuracy = {accuracy:.4f}")
    print(f"Modèle sauvegardé: {saved_path}")


def example_tensorflow():
    """Exemple: Ré-entraîner un modèle TensorFlow avec nouveaux hyperparamètres"""
    print("\n" + "="*60)
    print("EXEMPLE: TensorFlow")
    print("="*60)
    
    X, y = load_data()
    if X is None:
        return
    
    # Diviser les données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Normaliser
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Ré-entraîner avec de nouveaux hyperparamètres
    filepath = os.path.join(MODELS_DIR, "tensorflow_custom.keras")
    
    model, accuracy, saved_path = tensorflow_handler.retrain_and_save(
        X_train_scaled,
        y_train,
        X_test_scaled,
        y_test,
        filepath,
        input_shape=784,
        num_classes=10,
        epochs=30,  # Nouveau hyperparamètre
        batch_size=64,  # Nouveau hyperparamètre
        hidden_layers=[512, 256, 128],  # Nouveau hyperparamètre
        dropout_rate=0.4,  # Nouveau hyperparamètre
        activation="relu"
    )
    
    print(f"\nRésultat: Accuracy = {accuracy:.4f}")
    print(f"Modèle sauvegardé: {saved_path}")


def main():
    """Exécute tous les exemples"""
    print("="*80)
    print("EXEMPLES D'UTILISATION: Ré-entraînement avec nouveaux hyperparamètres")
    print("="*80)
    
    # Exemples individuels (décommentez celui que vous voulez tester)
    # example_logistic_regression()
    # example_random_forest()
    # example_svm()
    # example_tensorflow()
    
    print("\n[INFO] Pour exécuter un exemple, décommentez la fonction correspondante dans main()")
    print("[INFO] Ou utilisez directement les handlers dans votre code:")
    print("\nExemple:")
    print("  from model_handlers import logistic_regression_handler")
    print("  model, accuracy, path = logistic_regression_handler.retrain_and_save(")
    print("      X_train, y_train, X_test, y_test,")
    print("      'models/my_model.pkl',")
    print("      C=10.0, max_iter=2000")
    print("  )")


if __name__ == "__main__":
    main()

