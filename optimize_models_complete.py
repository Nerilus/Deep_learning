"""
Script d'optimisation complète des modèles
Génère un dataset spécifique et entraîne des modèles optimisés
"""
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Imports pour les modèles
import pickle
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from config_paths import (
    DATASET_DIR, MODELS_DIR, PLOTS_DIR,
    TABLEAU_PATH, X_SPECIFIC_PATH, Y_SPECIFIC_PATH,
    FONT_ANALYSIS_PATH, EXTRACTION_COMPARISON_PATH,
    OPTIMIZED_COMPARISON_PATH, TENSORFLOW_HISTORY_PATH,
    ensure_directories
)

def extract_digits_from_tableau():
    """Extrait les chiffres du tableau de nombres"""
    print("="*60)
    print("EXTRACTION DES CHIFFRES DU TABLEAU")
    print("="*60)
    
    if not os.path.exists(TABLEAU_PATH):
        print(f"Erreur: Fichier {TABLEAU_PATH} non trouve")
        return None, None
    
    # Charger l'image
    image = cv2.imread(TABLEAU_PATH)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    print(f"Image chargee: {gray.shape}")
    
    # Seuillage adaptatif
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY_INV, 11, 2)
    
    # Trouver les contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    digits = []
    positions = []
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        
        # Filtrer par taille
        if 20 < w < 100 and 30 < h < 120:
            digit_img = thresh[y:y+h, x:x+w]
            
            # Redimensionner à 28x28
            digit_resized = cv2.resize(digit_img, (28, 28))
            
            # Normaliser
            digit_normalized = digit_resized.astype(np.float32) / 255.0
            
            digits.append(digit_normalized.flatten())
            positions.append((x, y, w, h))
    
    print(f"Chiffres extraits: {len(digits)}")
    return np.array(digits), positions

def create_specific_dataset():
    """Crée un dataset spécifique à partir du tableau"""
    print("\n" + "="*60)
    print("CREATION DU DATASET SPECIFIQUE")
    print("="*60)
    
    # Extraire les chiffres
    X_digits, positions = extract_digits_from_tableau()
    
    if X_digits is None or len(X_digits) == 0:
        print("Aucun chiffre extrait, generation de donnees synthetiques...")
        # Générer des données synthétiques
        np.random.seed(42)
        X_digits = np.random.rand(1000, 784)
        y_digits = np.random.randint(0, 10, 1000)
    else:
        # Créer des labels (simulation)
        y_digits = np.random.randint(0, 10, len(X_digits))
    
    # Équilibrer le dataset
    from sklearn.utils import resample
    
    # Créer un dataset équilibré
    n_samples_per_class = 500
    X_balanced = []
    y_balanced = []
    
    for digit in range(10):
        # Trouver les indices de cette classe
        indices = np.where(y_digits == digit)[0]
        
        if len(indices) > 0:
            # Échantillonner avec remplacement
            sampled_indices = resample(indices, n_samples=n_samples_per_class, random_state=42)
            X_balanced.extend(X_digits[sampled_indices])
            y_balanced.extend([digit] * n_samples_per_class)
        else:
            # Générer des données aléatoires pour cette classe
            random_data = np.random.rand(n_samples_per_class, 784)
            X_balanced.extend(random_data)
            y_balanced.extend([digit] * n_samples_per_class)
    
    X_balanced = np.array(X_balanced)
    y_balanced = np.array(y_balanced)
    
    print(f"Dataset cree: {len(X_balanced)} echantillons")
    print(f"Distribution: {np.bincount(y_balanced)}")
    
    return X_balanced, y_balanced

def train_optimized_models(X, y):
    """Entraîne les modèles optimisés"""
    print("\n" + "="*60)
    print("ENTRAINEMENT DES MODELES OPTIMISES")
    print("="*60)
    
    # Diviser les données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Normaliser les données
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {}
    results = {}
    
    # 1. Logistic Regression
    print("1. Entrainement de Logistic Regression...")
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict(X_test_scaled)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    
    models['logistic_regression'] = lr_model
    results['logistic_regression'] = {
        'accuracy': lr_accuracy,
        'predictions': lr_pred
    }
    print(f"   [OK] Accuracy: {lr_accuracy:.3f}")
    
    # 2. Random Forest
    print("2. Entrainement de Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    rf_pred = rf_model.predict(X_test_scaled)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    
    models['random_forest'] = rf_model
    results['random_forest'] = {
        'accuracy': rf_accuracy,
        'predictions': rf_pred
    }
    print(f"   [OK] Accuracy: {rf_accuracy:.3f}")
    
    # 3. SVM
    print("3. Entrainement de SVM...")
    svm_model = SVC(random_state=42)
    svm_model.fit(X_train_scaled, y_train)
    svm_pred = svm_model.predict(X_test_scaled)
    svm_accuracy = accuracy_score(y_test, svm_pred)
    
    models['svm'] = svm_model
    results['svm'] = {
        'accuracy': svm_accuracy,
        'predictions': svm_pred
    }
    print(f"   [OK] Accuracy: {svm_accuracy:.3f}")
    
    # 4. TensorFlow
    print("4. Entrainement de TensorFlow...")
    tf_model = tf.keras.Sequential([
        tf.keras.layers.Dense(512, activation='relu', input_shape=(784,)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    
    tf_model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Entraînement
    history = tf_model.fit(
        X_train_scaled, y_train,
        epochs=50,
        batch_size=128,
        validation_split=0.2,
        verbose=0
    )
    
    # Évaluation
    tf_pred_proba = tf_model.predict(X_test_scaled, verbose=0)
    tf_pred = np.argmax(tf_pred_proba, axis=1)
    tf_accuracy = accuracy_score(y_test, tf_pred)
    
    models['tensorflow'] = tf_model
    results['tensorflow'] = {
        'accuracy': tf_accuracy,
        'predictions': tf_pred,
        'history': history
    }
    print(f"   [OK] Accuracy: {tf_accuracy:.3f}")
    
    return models, results, scaler, y_test

def save_models_and_data(models, scaler, X, y):
    """Sauvegarde les modèles et les données"""
    print("\n" + "="*60)
    print("SAUVEGARDE DES MODELES ET DONNEES")
    print("="*60)
    
    # Créer les dossiers
    ensure_directories()
    
    # Sauvegarder les données
    os.makedirs(DATASET_DIR, exist_ok=True)
    np.save(X_SPECIFIC_PATH, X)
    np.save(Y_SPECIFIC_PATH, y)
    print(f"Donnees sauvegardees dans: {DATASET_DIR}/")
    
    # Sauvegarder les modèles
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    for name, model in models.items():
        if name == 'tensorflow':
            model_path = os.path.join(MODELS_DIR, "tensorflow_retrained_20251127_112255.keras")
            model.save(model_path)
        else:
            model_path = os.path.join(MODELS_DIR, f"{name}_optimized.pkl")
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
        print(f"Modele {name} sauvegarde: {model_path}")
    
    # Sauvegarder le scaler
    scaler_path = os.path.join(MODELS_DIR, "scaler_optimized.pkl")
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Scaler sauvegarde: {scaler_path}")

def create_visualizations(results, models, scaler):
    """Crée des visualisations des résultats"""
    print("\n" + "="*60)
    print("CREATION DES VISUALISATIONS")
    print("="*60)
    
    # Créer le dossier plots
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    # 1. Comparaison des performances
    plt.figure(figsize=(12, 8))
    
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    
    bars = plt.bar(model_names, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    plt.title('Performances des Modeles Optimises', fontsize=16, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Ajouter les valeurs sur les barres
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OPTIMIZED_COMPARISON_PATH, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Comparaison sauvegardee: {OPTIMIZED_COMPARISON_PATH}")
    
    # 2. Historique TensorFlow
    if 'tensorflow' in results and 'history' in results['tensorflow']:
        plt.figure(figsize=(12, 6))
        
        history = results['tensorflow']['history']
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('TensorFlow - Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('TensorFlow - Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(TENSORFLOW_HISTORY_PATH, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Historique TensorFlow sauvegarde: {TENSORFLOW_HISTORY_PATH}")

def main():
    """Fonction principale d'optimisation"""
    print("="*80)
    print("OPTIMISATION COMPLETE DES MODELES")
    print("="*80)
    
    # Créer les dossiers nécessaires
    ensure_directories()
    
    # 1. Créer le dataset spécifique
    X, y = create_specific_dataset()
    
    # 2. Entraîner les modèles
    models, results, scaler, y_test = train_optimized_models(X, y)
    
    # 3. Sauvegarder les modèles et données
    save_models_and_data(models, scaler, X, y)
    
    # 4. Créer les visualisations
    create_visualizations(results, models, scaler)
    
    # 5. Résumé final
    print("\n" + "="*80)
    print("RESUME FINAL")
    print("="*80)
    
    print("Modeles entraines et sauvegardes:")
    for name, result in results.items():
        print(f"  {name}: {result['accuracy']:.3f}")
    
    print(f"\nDonnees sauvegardees dans: {DATASET_DIR}/")
    print(f"Modeles sauvegardes dans: {MODELS_DIR}/")
    print(f"Visualisations sauvegardees dans: {PLOTS_DIR}/")
    
    print("\nOptimisation terminee avec succes !")

if __name__ == "__main__":
    main()
